"""Thalamo-Basal Ganglia Loop (TRN Attention Gate + D1 Go / D2 No-Go Action Selection, ZERO backprop)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


ACTION_THINK = "THINK"
ACTION_SPEAK = "SPEAK"
ACTION_SILENCE = "SILENCE"
ACTIONS = (ACTION_THINK, ACTION_SPEAK, ACTION_SILENCE)


@dataclass
class BasalGangliaDecision:
    action: str  # "THINK" | "SPEAK" | "SILENCE"
    d1_go: float
    d2_nogo: float
    think_score: float
    speak_score: float
    silence_score: float
    thalamic_gates: dict[str, float]
    think_steps_used: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "d1_go": round(self.d1_go, 4),
            "d2_nogo": round(self.d2_nogo, 4),
            "think_score": round(self.think_score, 4),
            "speak_score": round(self.speak_score, 4),
            "silence_score": round(self.silence_score, 4),
            "thalamic_gates": {k: round(v, 3) for k, v in self.thalamic_gates.items()},
            "think_steps_used": int(self.think_steps_used),
            "reason": self.reason,
        }


class ThalamoBasalLoop:
    """
    Biologically grounded Thalamus + TRN + Basal Ganglia (Striatum D1 Go / D2 No-Go) loop.
    Operates 100% under @torch.no_grad() with local Dopamine-modulated Three-Factor updates:
      - Positive DA reinforces D1 (Go) and suppresses D2 (No-Go) for the chosen action.
      - Negative DA (e.g., high prediction error / auditory mismatch / hallucination)
        reinforces D2 (No-Go) and suppresses D1 (Go).

    Replaces manual OOD heuristics (`is_hard_gibberish`, `is_unknown_fact`, `q_fam` if-chains)
    with a continuous learned D1/D2 striatal gating decision (`THINK / SPEAK / SILENCE`).
    """

    FEAT_DIM: int = 16

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cpu")
        self._init_weights()
        self.last_decision = BasalGangliaDecision(
            action=ACTION_SPEAK,
            d1_go=0.5,
            d2_nogo=0.2,
            think_score=0.3,
            speak_score=0.5,
            silence_score=0.2,
            thalamic_gates={"l1": 1.0, "ca3": 0.6, "pfc": 0.8, "broca": 1.0},
        )
        self.decision_counts: dict[str, int] = {a: 0 for a in ACTIONS}
        self._last_features: torch.Tensor | None = None

    @torch.no_grad()
    def _init_weights(self) -> None:
        # Feature layout (16 dims):
        # [0]=1.0 (bias), [1]=free_energy, [2]=ca1_novelty, [3]=ca3_confidence,
        # [4]=da, [5]=serotonin_5ht, [6]=ach, [7]=ne,
        # [8]=think_step_ratio, [9]=sensory_coherence, [10]=pfc_energy,
        # [11]=working_mem_strength, [12..15]=compressed PFC state projections
        w_d1 = torch.zeros((3, self.FEAT_DIM), device=self.device, dtype=torch.float32)
        w_d2 = torch.zeros((3, self.FEAT_DIM), device=self.device, dtype=torch.float32)

        # Biologically plausible innate priors (subsequently refined via local DA plasticity):
        # Action 0 = THINK: driven by 5-HT patience, moderate uncertainty, and low think_step_ratio
        w_d1[0, 0] = 0.05
        w_d1[0, 1] = 0.45    # free_energy -> think more
        w_d1[0, 2] = 0.25    # moderate novelty -> query CA3/PFC
        w_d1[0, 5] = 0.90    # 5-HT patience -> deliberate longer
        w_d1[0, 8] = -1.25   # diminish THINK as think_step_ratio approaches 1
        w_d1[0, 10] = 0.30   # active PFC supports deliberation
        w_d2[0, 8] = 0.85    # inhibit endless thinking once budget is spent

        # Action 1 = SPEAK: driven by CA3 confidence, sensory coherence, DA, and low novelty/free_energy
        w_d1[1, 0] = 0.10
        w_d1[1, 3] = 1.45    # high CA3 confidence / familiarity -> Go SPEAK
        w_d1[1, 4] = 0.35    # positive DA -> Go
        w_d1[1, 9] = 0.65    # coherent sensory signal -> Go
        w_d1[1, 11] = 0.40   # active working memory context -> Go
        w_d1[1, 8] = 0.45    # more ready to speak after thinking
        # D2 (No-Go) on SPEAK: fires strongly on high CA1 novelty + high free energy + low CA3 confidence
        w_d2[1, 1] = 0.80    # high prediction error -> No-Go
        w_d2[1, 2] = 1.35    # high CA1 novelty -> No-Go (prevent hallucination!)
        w_d2[1, 3] = -0.95   # strong CA3 match releases D2 brake
        w_d2[1, 7] = 0.20    # acute NE spike encourages caution
        w_d2[1, 9] = -0.55   # incoherent/gibberish sensory input raises D2 brake

        # Action 2 = SILENCE / HONEST IGNORANCE: wins when CA1 novelty & free energy are high and CA3 is empty/weak
        w_d1[2, 0] = -0.15
        w_d1[2, 1] = 0.70    # high prediction error -> honest ignorance
        w_d1[2, 2] = 1.25    # high CA1 novelty -> honest ignorance
        w_d1[2, 3] = -1.35   # strong CA3 match suppresses ignorance
        w_d1[2, 9] = -0.50   # low sensory coherence -> honest ignorance
        w_d1[2, 11] = -0.25  # active conversation context reduces false ignorance
        w_d2[2, 3] = 0.75    # CA3 match inhibits SILENCE

        self.w_d1 = w_d1
        self.w_d2 = w_d2
        self.total_updates: int = 0

    @torch.no_grad()
    def to(self, device: torch.device) -> "ThalamoBasalLoop":
        self.device = device
        self.w_d1 = self.w_d1.to(device=device)
        self.w_d2 = self.w_d2.to(device=device)
        return self

    @torch.no_grad()
    def build_features(
        self,
        *,
        pfc_state: torch.Tensor | None,
        free_energy: float,
        ca1_novelty: float,
        ca3_confidence: float,
        da: float,
        serotonin_5ht: float,
        ach: float,
        ne: float,
        think_step: int = 0,
        max_think_steps: int = 3,
        sensory_coherence: float = 1.0,
        working_mem_strength: float = 0.0,
    ) -> torch.Tensor:
        feat = torch.zeros((self.FEAT_DIM,), device=self.device, dtype=torch.float32)
        feat[0] = 1.0
        feat[1] = max(0.0, min(2.0, float(free_energy)))
        feat[2] = max(0.0, min(1.0, float(ca1_novelty)))
        feat[3] = max(0.0, min(1.0, float(ca3_confidence)))
        feat[4] = max(-0.5, min(2.0, float(da))) * 0.5
        feat[5] = max(0.0, min(1.0, float(serotonin_5ht)))
        feat[6] = max(0.0, min(1.0, float(ach)))
        feat[7] = max(0.0, min(2.5, float(ne))) * 0.4
        feat[8] = min(1.5, float(think_step) / float(max(1, max_think_steps)))
        feat[9] = max(0.0, min(1.0, float(sensory_coherence)))
        feat[11] = max(0.0, min(1.0, float(working_mem_strength)))

        if pfc_state is not None and pfc_state.numel() > 0:
            p = pfc_state.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            feat[10] = min(1.0, float(p.norm().item()))
            # Deterministic 4-band summary of PFC population activity
            chunks = torch.chunk(p, 4)
            for i, ch in enumerate(chunks[:4]):
                feat[12 + i] = float(ch.mean().item()) * 4.0
        return feat

    @torch.no_grad()
    def decide(
        self,
        *,
        pfc_state: torch.Tensor | None,
        free_energy: float,
        ca1_novelty: float,
        ca3_confidence: float,
        da: float,
        serotonin_5ht: float,
        ach: float,
        ne: float,
        think_step: int = 0,
        max_think_steps: int = 3,
        sensory_coherence: float = 1.0,
        working_mem_strength: float = 0.0,
        motor_atonia: bool = False,
        allow_think: bool = True,
    ) -> BasalGangliaDecision:
        """
        Evaluate Striatum D1 (Go) vs D2 (No-Go) and TRN thalamic routing gates.
        """
        feat = self.build_features(
            pfc_state=pfc_state,
            free_energy=free_energy,
            ca1_novelty=ca1_novelty,
            ca3_confidence=ca3_confidence,
            da=da,
            serotonin_5ht=serotonin_5ht,
            ach=ach,
            ne=ne,
            think_step=think_step,
            max_think_steps=max_think_steps,
            sensory_coherence=sensory_coherence,
            working_mem_strength=working_mem_strength,
        )
        self._last_features = feat

        # Dopamine amplifies D1 (Go) and attenuates D2 (No-Go)
        da_clamped = max(-0.5, min(2.0, float(da)))
        d1_gain = 1.0 + 0.20 * da_clamped
        d2_gain = max(0.45, 1.10 - 0.15 * da_clamped)

        d1_raw = torch.sigmoid(d1_gain * (self.w_d1 @ feat))  # [3]
        d2_raw = torch.sigmoid(d2_gain * (self.w_d2 @ feat))  # [3]
        net = d1_raw - d2_raw  # Direct - Indirect striatal drive

        think_score = float(net[0].item())
        speak_score = float(net[1].item())
        silence_score = float(net[2].item())
        d1_speak = float(d1_raw[1].item())
        d2_speak = float(d2_raw[1].item())

        if motor_atonia:
            # REM sleep physiological motor atonia: SPEAK is strictly inhibited
            action = ACTION_THINK if allow_think else ACTION_SILENCE
            reason = "rem_motor_atonia"
        elif allow_think and think_step < max_think_steps and think_score > max(speak_score, silence_score):
            action = ACTION_THINK
            reason = "5ht_deliberation"
        elif d2_speak > d1_speak + 0.04 or silence_score > speak_score:
            action = ACTION_SILENCE
            reason = "d2_nogo_uncertainty"
        else:
            action = ACTION_SPEAK
            reason = "d1_go_release"

        # TRN Thalamic attention routing gates
        g_l1 = max(0.15, min(1.0, 0.35 + 0.65 * float(ach)))
        g_ca3 = max(0.15, min(1.0, 0.25 + 0.75 * (1.0 - 0.5 * float(ach)) + 0.25 * float(ca3_confidence)))
        g_pfc = max(0.25, min(1.0, 0.45 + 0.55 * float(serotonin_5ht)))
        g_broca = 1.0 if (action == ACTION_SPEAK and not motor_atonia) else 0.0

        self.decision_counts[action] = self.decision_counts.get(action, 0) + 1
        decision = BasalGangliaDecision(
            action=action,
            d1_go=d1_speak,
            d2_nogo=d2_speak,
            think_score=think_score,
            speak_score=speak_score,
            silence_score=silence_score,
            thalamic_gates={"l1": g_l1, "ca3": g_ca3, "pfc": g_pfc, "broca": g_broca},
            think_steps_used=int(think_step),
            reason=reason,
        )
        self.last_decision = decision
        return decision

    @torch.no_grad()
    def update_from_outcome(
        self,
        action: str,
        reward_da: float,
        features: torch.Tensor | None = None,
        lr: float = 0.04,
    ) -> None:
        """
        Local Dopamine-modulated Three-Factor striatal learning (ZERO backprop):
          - reward_da > 0: strengthens D1 (Go) and weakens D2 (No-Go) for `action`.
          - reward_da < 0: weakens D1 (Go) and strengthens D2 (No-Go) for `action`.
        """
        if action not in ACTIONS:
            return
        feat = features if features is not None else self._last_features
        if feat is None:
            return
        feat = feat.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        idx = ACTIONS.index(action)
        r = max(-1.5, min(1.5, float(reward_da)))
        step = float(lr) * r
        self.w_d1[idx].add_(feat, alpha=step).clamp_(-3.0, 3.0)
        self.w_d2[idx].add_(feat, alpha=-step).clamp_(-3.0, 3.0)
        self.total_updates += 1

    def export_state(self) -> dict[str, Any]:
        return {
            "w_d1": self.w_d1.detach().cpu(),
            "w_d2": self.w_d2.detach().cpu(),
            "total_updates": self.total_updates,
            "decision_counts": dict(self.decision_counts),
        }

    @torch.no_grad()
    def import_state(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        if "w_d1" in state and isinstance(state["w_d1"], torch.Tensor) and state["w_d1"].shape == self.w_d1.shape:
            self.w_d1.copy_(state["w_d1"].to(device=self.device, dtype=torch.float32))
        if "w_d2" in state and isinstance(state["w_d2"], torch.Tensor) and state["w_d2"].shape == self.w_d2.shape:
            self.w_d2.copy_(state["w_d2"].to(device=self.device, dtype=torch.float32))
        self.total_updates = int(state.get("total_updates", self.total_updates))
        dc = state.get("decision_counts")
        if isinstance(dc, dict):
            for k in ACTIONS:
                if k in dc:
                    self.decision_counts[k] = int(dc[k])
