"""Targeted verification tests for the 5 post-audit fixes."""
from __future__ import annotations

from unittest.mock import patch

import torch

from brain.agent import SleepingBrain
from brain.config import BrainConfig
from brain.developmental_trainer import (
    DevelopmentalTrainer,
    _AGE2_EVAL_STIMULI,
    _AGE5_EVAL_OOD_NEGATIVES,
    _AGE5_EVAL_ONESHOT_FACTS,
    _AGE8_EVAL_2HOP_TRIPLES,
    _AGE8_EVAL_REVERSED_ROLES,
    _AGE12_EVAL_LOGIC_RIDDLES,
    _TRAIN_5Y_CALIBRATION_NEGATIVES,
    _TRAIN_FALLBACK_TEXTS,
)
from brain.hippocampus import Hippocampus, HippocampusCircuit
from brain.living_brain import LivingBrainEngine
from brain.unified_cortical_engine import UnifiedCorticalEngine


def _make_tiny_brain(tmp_path, *, load_language_mode: str = "sync") -> SleepingBrain:
    cfg = BrainConfig(
        num_neurons=64,
        sdr_k=4,
        num_columns=4,
        column_dim=16,
        broca_dim=64,
        broca_layers=2,
        broca_heads=2,
        broca_ff_dim=128,
        broca_use_moe=False,
        wernicke_layers=2,
        wernicke_heads=2,
        wernicke_ff_dim=128,
        broca_max_new_bytes=24,
        living_use_adlif=True,
        living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64),
        bio_synapse_dtype="bf16",
        state_dir=str(tmp_path / "state"),
        auditory_feedback_enabled=True,
    )
    brain = SleepingBrain(cfg=cfg, base_dir=tmp_path, load_language_mode=load_language_mode)
    brain.living_brain.stop_spontaneous_clock()
    return brain


# ── Audit 1: Auditory Loop executes in _prepare_tensor_thought without exceptions ──

def test_audit1_auditory_loop_runs_during_chat_turn(tmp_path):
    brain = _make_tiny_brain(tmp_path, load_language_mode="sync")
    try:
        assert "ne_after" not in brain.cortical_engine.last_auditory_report

        # Wrap deliberate_and_critique so an untrained tiny Broca always emits a non-empty Polish draft,
        # while keeping real `language_cortex.perceive_one(draft)` and `cortical_engine.audit_speech(...)`!
        orig_delib = brain.language_cortex.deliberate_and_critique

        def _wrapped_delib(*args, **kwargs):
            res = orig_delib(*args, **kwargs)
            if not res.get("draft"):
                res["draft"] = "Warszawa leży nad Wisłą."
            return res

        with patch.object(brain.language_cortex, "deliberate_and_critique", side_effect=_wrapped_delib):
            # Also seed an engram so Basal Ganglia takes SPEAK path through deliberate_and_critique
            seed_w = brain.language_cortex.perceive_one("Warszawa leży nad Wisłą.")
            brain.hippocampus.record_engram(seed_w.sdr[0], importance=5.0, preview_label="test")
            brain.cortical_engine.wake(seed_w.columns[0], valence=0.5, pinned=True)
            # Call _prepare_tensor_thought directly via chat()
            reply = brain.chat("Warszawa leży nad Wisłą.")
            assert isinstance(reply, dict) and isinstance(reply.get("reply"), str) and len(reply["reply"]) > 0

        rep = brain.cortical_engine.last_auditory_report
        assert rep, "audit_speech did not run or did not update last_auditory_report!"
        assert "auditory_pe" in rep
        assert "repetition_ratio" in rep
        assert "ne_after" in rep
        assert "needs_correction" in rep
        assert 0.0 <= float(rep["auditory_pe"]) <= 1.0
    finally:
        brain.shutdown()


# ── Audit 2: HippocampusCircuit persistence & record_engrams_batch feeding ──

def test_audit2_hippocampus_circuit_batch_feeding_and_persistence():
    device = torch.device("cpu")
    hippo = Hippocampus(
        num_neurons=64, sdr_k=6, max_short_term_memories=128, max_semantic_memories=128, device=device
    )

    torch.manual_seed(7)
    batch = torch.zeros(5, 64)
    for i in range(5):
        idx = torch.arange(i * 6, i * 6 + 6) % 64
        batch[i, idx] = 1.0 / (6.0 ** 0.5)

    recorded = hippo.record_engrams_batch(
        batch, importances=[4] * 5, preview_labels=[f"fact_{i}" for i in range(5)]
    )
    assert len(recorded) == 5
    assert len(hippo.circuit) == 5

    rec_before = hippo.circuit.retrieve(batch[2])
    assert rec_before["best_id"] != ""
    assert rec_before["ca3_confidence"] > 0.5

    # Export and restore into a brand-new Hippocampus
    exported = hippo.export_sparse_tensors()
    exported_meta = hippo.export_metadata()
    assert "circuit" in exported
    assert len(exported["circuit"]["episode_ids"]) == 5

    hippo_restored = Hippocampus(
        num_neurons=64, sdr_k=6, max_short_term_memories=128, max_semantic_memories=128, device=device
    )
    hippo_restored.import_state(exported, exported_meta)
    assert len(hippo_restored.circuit) == 5
    rec_after = hippo_restored.circuit.retrieve(batch[2])
    assert rec_after["best_id"] == rec_before["best_id"]
    assert abs(rec_after["ca3_confidence"] - rec_before["ca3_confidence"]) < 1e-4

    # Backward compatibility: legacy checkpoint without "circuit" key loads cleanly
    legacy = dict(exported)
    legacy.pop("circuit", None)
    hippo_legacy = Hippocampus(
        num_neurons=64, sdr_k=6, max_short_term_memories=128, max_semantic_memories=128, device=device
    )
    hippo_legacy.import_state(legacy, exported_meta)
    assert len(hippo_legacy.circuit) == 0
    assert len(hippo_legacy.short_term) == 5


# ── Audit 3: Bio-telemetry PEER keys & AdLIF NE cortical_gain modulation ──

def test_audit3_bio_telemetry_peer_keys_and_ne_gain(tmp_path):
    brain = _make_tiny_brain(tmp_path, load_language_mode="none")
    try:
        fake_peer = {
            "ram_bank_mb": 2048.0,
            "hit_rate_pct": 94.5,
            "vram_cache_mb": 256.0,
            "total_experts": 1024,
        }
        with patch.object(brain.language_cortex.broca_module, "get_peer_cache_stats", return_value=fake_peer):
            bt = brain._build_bio_telemetry()
        pager = bt["pager"]
        assert pager["ram_bank_mb"] == 2048.0
        assert pager["pinned_gb"] == 2.0
        assert pager["hit_rate_pct"] == 94.5
        assert abs(pager["hit_rate"] - 0.945) < 1e-4
    finally:
        brain.shutdown()

    # Verify NE cortical_gain actually modulates _adlif_step membrane potential / drive
    torch.manual_seed(123)
    eng_low = LivingBrainEngine(
        sensory_dim=64, target_device="ram", bio_synapse_dtype="bf16",
        use_adlif=True, use_dale_projections=True, cortical_sizes=(128, 96, 64),
    )
    eng_low.adlif_noise_std = 0.0
    eng_high = LivingBrainEngine(
        sensory_dim=64, target_device="ram", bio_synapse_dtype="bf16",
        use_adlif=True, use_dale_projections=True, cortical_sizes=(128, 96, 64),
    )
    eng_high.adlif_noise_std = 0.0
    eng_high.import_state(eng_low.export_state())

    basal = torch.randn(128) * 0.5
    apical = torch.zeros(128)

    # Warm up microcircuit identically once
    torch.manual_seed(99)
    eng_low._adlif_step("l1", basal, apical, 0.0)
    torch.manual_seed(99)
    eng_high._adlif_step("l1", basal, apical, 0.0)

    # Now set distinct NE levels (tonic NE=0.35 -> gain=1.00 vs phasic burst NE=2.0 -> gain=1.12)
    eng_low.neuromod.noradrenaline = 0.35
    eng_high.neuromod.noradrenaline = 2.0
    assert eng_high.neuromod.cortical_gain > eng_low.neuromod.cortical_gain + 0.10

    eng_low._microcircuits["l1"].voltage.zero_()
    eng_high._microcircuits["l1"].voltage.zero_()
    eng_low._microcircuits["l1"].threshold.fill_(10.0)   # prevent reset so we inspect pure membrane voltage
    eng_high._microcircuits["l1"].threshold.fill_(10.0)

    eng_low._adlif_step("l1", basal, apical, 0.0)
    eng_high._adlif_step("l1", basal, apical, 0.0)

    v_low = float(eng_low._microcircuits["l1"].voltage.mean().item())
    v_high = float(eng_high._microcircuits["l1"].voltage.mean().item())
    assert v_high > v_low * 1.10, f"Expected NE gain to boost membrane drive: v_low={v_low}, v_high={v_high}"


# ── Audit 4: Zero train/test leakage, honest Broca gating, SleepingBrain.run_developmental_stage ──

def test_audit4_no_train_test_leakage_and_honest_broca_gating(tmp_path):
    train_corpus = set()
    for items in _TRAIN_FALLBACK_TEXTS.values():
        train_corpus.update(items)
    train_corpus.update(_TRAIN_5Y_CALIBRATION_NEGATIVES)

    eval_texts = set(_AGE2_EVAL_STIMULI) | set(_AGE5_EVAL_OOD_NEGATIVES)
    for q, a in _AGE5_EVAL_ONESHOT_FACTS:
        eval_texts.add(q)
        eval_texts.add(a)
        eval_texts.add(f"{q} {a}")
    for s1, s2 in _AGE8_EVAL_REVERSED_ROLES:
        eval_texts.add(s1)
        eval_texts.add(s2)
    for p1, p2, c in _AGE8_EVAL_2HOP_TRIPLES:
        eval_texts.update([p1, p2, c])
    for p1, p2, q, a, w in _AGE12_EVAL_LOGIC_RIDDLES:
        eval_texts.update([p1, p2, q, a, w])

    overlap = train_corpus & eval_texts
    assert not overlap, f"Train/test leakage detected: {overlap}"

    # Verify DevelopmentalTrainer without Broca never fakes passed=True or hardcoded loss 1.65
    cfg = BrainConfig(
        num_neurons=128, sdr_k=6, num_columns=4, column_dim=32,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(256, 192, 128), bio_synapse_dtype="bf16",
    )
    eng = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
    hc = HippocampusCircuit(ec_dim=128, dg_size=8192, dg_k=32, device=torch.device("cpu"))
    trainer = DevelopmentalTrainer(eng, hc)
    trainer.train_stage("2y", max_steps=20, broca_train_fn=None)
    g2 = trainer.test_age_2()
    assert g2.broca_status == "broca_skipped"
    assert g2.metrics["broca_skipped"] is True
    assert g2.metrics["broca_loss"] is None
    assert g2.passed is False  # Never fake passed=True when Broca wasn't evaluated!

    # Verify SleepingBrain.run_developmental_stage trains Broca for real & updates self.stage_gates
    brain = _make_tiny_brain(tmp_path, load_language_mode="sync")
    try:
        res = brain.run_developmental_stage("2y", max_steps=16, train_broca=True, broca_epochs=1)
        assert "2y" in brain.stage_gates
        gate = res["gate"]
        assert gate["broca_status"] == "evaluated"
        assert gate["metrics"]["broca_skipped"] is False
        assert gate["metrics"]["broca_loss"] is not None
        assert float(gate["metrics"]["broca_loss"]) > 0.0
        assert float(gate["metrics"]["broca_loss"]) != 1.65
    finally:
        brain.shutdown()


# ── Audit 5: ErrorGatedClock & Int4BlockSynapseMatrix wired under BrainConfig flags ──

def test_audit5_error_gated_clock_and_int4_synapses_active_path():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = BrainConfig(
        num_neurons=128,
        sdr_k=6,
        num_columns=4,
        column_dim=32,
        living_use_adlif=True,
        living_use_dale_projections=True,
        living_cortical_sizes=(256, 256, 128),
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
        use_error_gated_clock=True,
        use_int4_synapses=True,
    )
    eng = UnifiedCorticalEngine(cfg, device, 14.0)
    lb = eng.clock
    assert lb.use_error_gated_clock is True
    assert lb.use_int4_synapses is True
    assert set(lb._int4_mirrors.keys()) == {"W_12", "W_23", "G_21", "G_32"}

    # Run 32 ticks alternating low novelty and high novelty so all clock modes exercise
    x = torch.randn(4, 32, device=device)
    for t in range(32):
        nov = 0.85 if (t % 9 == 0) else 0.05
        lb.cognitive_step(x.reshape(-1), allow_growth=False, spontaneous=False, ca1_novelty=nov)

    counts = lb.error_clock.graph_counts
    assert sum(counts.values()) == 32
    assert counts["Graph_Full"] >= 4
    assert (counts["Graph_L1_Only"] + counts["Graph_L1_L2"]) >= 10

    snap = lb.snapshot()
    assert snap["use_error_gated_clock"] is True
    assert snap["use_int4_synapses"] is True
    assert snap["last_clock_mode"] in ("Graph_L1_Only", "Graph_L1_L2", "Graph_Full")
    assert sum(snap["error_clock_counts"].values()) == 32

    for t_state in (lb.state_l1, lb.state_l2, lb.state_l3, lb.state_assoc):
        assert torch.isfinite(t_state).all()
