from __future__ import annotations

import re
from typing import Any

import torch

from .basal_ganglia import ACTION_SILENCE, ACTION_SPEAK, ACTION_THINK, BasalGangliaDecision
from .config import BrainConfig
from .living_brain import LivingBrainEngine, LivingStepTelemetry
from .neural_cortex import BiologicalAssociativeCortex, CortexThought
from .neuroscale import resolve_profile_cortical_sizes


class UnifiedCorticalEngine:
    """
    Unified Cognitive-Linguistic Cortical Engine combining:
      - Continuous-time two-compartment AdLIF cortical clock (`L1 -> L2 -> PFC` + 80/20 Dale + STP)
      - 4-channel NeuromodulatorBus (`NE / DA / ACh / 5-HT`) & Three-Factor Sparse Plasticity
      - Thalamo-Basal Ganglia Loop (`THINK / SPEAK / SILENCE` + TRN attention routing)
      - Associative readout projecting cortical/hippocampal state into Broca `Z_ctx` columns
      - Auditory self-monitoring feedback loop (`Broca -> Cortex_L1`)
    """

    def __init__(self, cfg: BrainConfig, device: torch.device, vram_limit_gb: float):
        self.cfg = cfg
        self.device = device
        if not cfg.living_use_adlif:
            self.associative = BiologicalAssociativeCortex(cfg, device)
        vram_limit_mb = vram_limit_gb * (1e9 / 1024.0**2)
        resolved_sizes = cfg.living_cortical_sizes
        if resolved_sizes is None:
            resolved_sizes = resolve_profile_cortical_sizes(
                getattr(cfg, "neuroscale_profile", "COMPACT"),
                use_int4_synapses=bool(getattr(cfg, "use_int4_synapses", False)),
            )
        self.clock = LivingBrainEngine(
            target_device="gpu" if device.type == "cuda" else "ram",
            memory_budget_mb=min(cfg.living_brain_budget_mb, max(128.0, vram_limit_mb * 0.15)),
            bio_synapse_dtype=cfg.bio_synapse_dtype,
            max_total_vram_mb=vram_limit_mb,
            use_adlif=cfg.living_use_adlif,
            use_dale_projections=cfg.living_use_dale_projections,
            cortical_sizes=resolved_sizes,
            use_error_gated_clock=bool(getattr(cfg, "use_error_gated_clock", False)),
            use_int4_synapses=bool(getattr(cfg, "use_int4_synapses", False)),
        )
        self.clock.neuromod.set_age_stage(getattr(cfg, "brain_age_stage", "5y"))
        if cfg.living_use_adlif:
            self.associative = self._build_associative_readout()
        self.last_auditory_report: dict[str, Any] = {
            "auditory_pe": 0.0,
            "repetition_ratio": 0.0,
            "needs_correction": False,
        }

    def _build_associative_readout(self) -> BiologicalAssociativeCortex:
        return BiologicalAssociativeCortex(
            self.cfg,
            self.device,
            clock_association=self.clock.get_cortical_association_vector if self.clock.use_adlif else None,
        )

    @torch.no_grad()
    def wake(
        self,
        columns: torch.Tensor,
        *,
        valence: float,
        pinned: bool,
        ca1_novelty: float | None = None,
    ) -> tuple[LivingStepTelemetry, torch.Tensor]:
        with self.clock.lock:
            telemetry = self.clock.cognitive_step(
                columns,
                external_valence=valence,
                pinned=pinned,
                ca1_novelty=ca1_novelty,
            )
            association = self.clock.get_cortical_association_vector(top_k_m2=3)
        return telemetry, association

    @torch.no_grad()
    def deliberate_and_decide(
        self,
        sensory_columns: torch.Tensor,
        *,
        ca1_novelty: float,
        ca3_confidence: float,
        sensory_coherence: float = 1.0,
        working_mem_strength: float = 0.0,
        motor_atonia: bool = False,
    ) -> tuple[BasalGangliaDecision, LivingStepTelemetry, torch.Tensor]:
        """
        Execute 5-HT-paced internal reasoning ticks (`PFC <-> CA3 <-> L2`) governed by
        ThalamoBasalLoop (D1 Go / D2 No-Go) until `SPEAK` or `SILENCE` is selected.
        """
        with self.clock.lock:
            max_steps = self.clock.neuromod.max_think_steps
            tel = self.clock.last_telemetry
            decision: BasalGangliaDecision | None = None
            cur_nov = float(ca1_novelty)
            cur_conf = float(ca3_confidence)

            for step_i in range(max_steps + 1):
                allow_think = step_i < max_steps
                decision = self.clock.basal_ganglia.decide(
                    pfc_state=self.clock.state_l3,
                    free_energy=tel.surprise,
                    ca1_novelty=cur_nov,
                    ca3_confidence=cur_conf,
                    da=self.clock.neuromod.dopamine,
                    serotonin_5ht=self.clock.neuromod.serotonin,
                    ach=self.clock.neuromod.acetylcholine,
                    ne=self.clock.neuromod.noradrenaline,
                    think_step=step_i,
                    max_think_steps=max_steps,
                    sensory_coherence=sensory_coherence,
                    working_mem_strength=working_mem_strength,
                    motor_atonia=motor_atonia,
                    allow_think=allow_think,
                )
                if decision.action != ACTION_THINK:
                    break
                # Execute one internal PFC <-> L2 <-> M2 reasoning tick without opening motor output
                tel = self.clock.cognitive_step(
                    sensory_columns,
                    allow_growth=False,
                    spontaneous=False,
                    ca1_novelty=cur_nov,
                )
                # Internal deliberation gently refines free energy / confidence if PE drops
                if tel.learning_progress > 0.0:
                    cur_conf = min(1.0, cur_conf + 0.08 * tel.learning_progress)
                    cur_nov = max(0.0, cur_nov - 0.06 * tel.learning_progress)

            assert decision is not None
            assoc = self.clock.get_cortical_association_vector(top_k_m2=3)
            return decision, tel, assoc

    @torch.no_grad()
    def audit_speech(
        self,
        speech_columns: torch.Tensor,
        speech_text: str,
        *,
        pe_threshold: float = 0.72,
        rep_threshold: float = 0.48,
    ) -> dict[str, Any]:
        """
        Auditory feedback loop (`Broca -> Cortex_L1`):
        Feeds generated Broca speech back into `Cortex_L1` to hear errors or repetition loops
        in flight. High auditory prediction error or repetition triggers phasic NE + D2 No-Go.
        """
        words = [w.lower() for w in re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+", speech_text or "")]
        rep_ratio = 0.0
        if len(words) >= 6:
            bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
            rep_ratio = 1.0 - (len(set(bigrams)) / float(max(1, len(bigrams))))

        with self.clock.lock:
            tel = self.clock.cognitive_step(
                speech_columns,
                external_valence=-0.35 if rep_ratio > rep_threshold else 0.10,
                allow_growth=False,
                spontaneous=False,
            )
            aud_pe = float(tel.surprise_l1)
            needs_correction = bool(aud_pe > float(pe_threshold) or rep_ratio > float(rep_threshold))
            bg_feats = self.clock.basal_ganglia._last_features
            if bg_feats is None:
                bg_feats = self.clock.basal_ganglia.build_features(
                    pfc_state=self.clock.state_l3,
                    free_energy=aud_pe,
                    ca1_novelty=self.clock.neuromod.ca1_novelty,
                    ca3_confidence=max(0.0, 1.0 - aud_pe),
                    da=self.clock.neuromod.dopamine,
                    serotonin_5ht=self.clock.neuromod.serotonin,
                    ach=self.clock.neuromod.acetylcholine,
                    ne=self.clock.neuromod.noradrenaline,
                )
            if needs_correction:
                # Phasic NE spike + negative DA feedback onto D1/D2 SPEAK pathway
                self.clock.neuromod.noradrenaline = min(2.5, self.clock.neuromod.noradrenaline + 0.55)
                self.clock.basal_ganglia.update_from_outcome(ACTION_SPEAK, reward_da=-0.55, features=bg_feats, lr=0.04)
            else:
                self.clock.basal_ganglia.update_from_outcome(ACTION_SPEAK, reward_da=0.20, features=bg_feats, lr=0.02)

        report = {
            "auditory_pe": round(aud_pe, 4),
            "repetition_ratio": round(rep_ratio, 4),
            "needs_correction": needs_correction,
            "ne_after": round(self.clock.neuromod.noradrenaline, 3),
        }
        self.last_auditory_report = report
        return report

    def accept_thought(self, thought: CortexThought) -> None:
        self.clock.accept_associative_feedback(thought.columns_star[-1])

    def graph(self, max_edges: int, engram_bank: torch.Tensor | None) -> dict[str, Any]:
        if not self.clock.use_adlif:
            return self.associative.compute_2d_projection(max_edges=max_edges, engram_bank=engram_bank)
        with self.clock.lock:
            return self.associative.compute_2d_projection(
                max_edges=max_edges,
                clock_graph=(self.clock.W_assoc_rec, self.clock.state_assoc, self.clock.thresh_assoc),
            )

    def export_state(self) -> dict[str, Any]:
        with self.clock.lock:
            return {
                "cortex": self.associative.export_state(),
                "living_brain": self.clock.export_state(),
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self.clock.lock:
            self.associative.import_state(state["cortex"])
            if "living_brain" in state:
                self.clock.import_state(state["living_brain"])

    def reset(self) -> None:
        with self.clock.lock:
            self.clock.reset()
            self.associative = self._build_associative_readout()
