"""Tests for Stage 4: Broca isolation, Auditory Loop (Broca -> Cortex_L1), DMN/Sleep NREM/REM physiology."""
from __future__ import annotations

import torch

from brain.basal_ganglia import ACTION_SPEAK
from brain.config import BrainConfig
from brain.unified_cortical_engine import UnifiedCorticalEngine


def test_stage4_broca_verbatim_isolation_default():
    cfg = BrainConfig()
    assert cfg.broca_use_verbatim_prompt is False
    assert cfg.living_use_adlif is True
    assert cfg.living_use_dale_projections is True
    assert cfg.max_vram_gb == 14.0
    assert cfg.max_ram_gb == 16.0
    assert cfg.max_pinned_ram_gb == 10.5


def test_stage4_auditory_loop_detects_repetition_and_triggers_ne_d2():
    cfg = BrainConfig(
        num_neurons=64, sdr_k=4, num_columns=4, column_dim=16,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64), bio_synapse_dtype="bf16",
    )
    engine = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
    cols = torch.randn(4, 16)
    engine.wake(cols, valence=0.2, pinned=False)

    ne_before = engine.clock.neuromod.noradrenaline
    w_d2_speak_before = engine.clock.basal_ganglia.w_d2[1].clone()
    rep_text = "kot jest kot jest kot jest kot jest kot jest kot jest"
    rep = engine.audit_speech(cols, rep_text)
    assert rep["repetition_ratio"] > 0.48
    assert rep["needs_correction"] is True
    assert engine.clock.neuromod.noradrenaline > ne_before
    # Negative DA updated D2 No-Go weights on SPEAK without autograd
    assert not engine.clock.basal_ganglia.w_d2.requires_grad
    assert engine.clock.basal_ganglia.total_updates >= 1
    assert not torch.equal(engine.clock.basal_ganglia.w_d2[1], w_d2_speak_before)


def test_stage4_sleep_pressure_nrem_rewiring_and_rem_atonia():
    cfg = BrainConfig(
        num_neurons=64, sdr_k=4, num_columns=4, column_dim=16,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64), bio_synapse_dtype="bf16",
    )
    engine = UnifiedCorticalEngine(cfg, torch.device("cpu"), 14.0)
    for _ in range(15):
        engine.wake(torch.randn(4, 16), valence=0.3, pinned=False)
    pressure_awake = engine.clock.sleep_pressure
    assert pressure_awake > 0.10

    nrem_res = engine.clock.sleep_consolidate_replay(replay_steps=6)
    assert "rewired_synapses" in nrem_res
    assert engine.clock.sleep_pressure < pressure_awake
    for circ in engine.clock._microcircuits.values():
        assert float(circ.adaptation.abs().max().item()) == 0.0

    # REM phase with motor atonia must never select SPEAK
    for _ in range(5):
        engine.clock.neuromod.update(free_energy=0.3, sleep_phase="REM")
    dec, _, _ = engine.deliberate_and_decide(
        torch.randn(4, 16), ca1_novelty=0.1, ca3_confidence=0.95, motor_atonia=True
    )
    assert dec.action != ACTION_SPEAK
    assert dec.thalamic_gates["broca"] == 0.0


def test_stage7_snapshot_bio_telemetry_fields(tmp_path):
    from brain.agent import SleepingBrain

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
        living_use_adlif=True,
        living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64),
        bio_synapse_dtype="bf16",
        state_dir=str(tmp_path / "state"),
    )
    brain = SleepingBrain(cfg=cfg, base_dir=tmp_path, load_language_mode="none")
    try:
        brain.living_brain.stop_spontaneous_clock()
        snap = brain.snapshot()
        assert "bio_telemetry" in snap
        bt = snap["bio_telemetry"]
        for key in (
            "brain_age_stage", "neuroscale_profile", "profile_validation", "stage_gates",
            "firing_rate", "sparsity_pct", "alarms", "ei_balance", "free_energy_ema",
            "chemistry", "basal_ganglia", "ms_per_tick", "pager",
            "peak_vram_gb", "peak_ram_gb", "within_hard_limits",
        ):
            assert key in bt, f"Missing bio_telemetry key: {key}"
        assert set(bt["chemistry"].keys()) >= {"DA", "ACh", "NE", "5-HT", "ca1_novelty", "sleep_pressure"}
        assert bt["within_hard_limits"] is True
        assert bt["peak_vram_gb"] <= 14.0
        assert bt["peak_ram_gb"] <= 16.0
        # Legacy UI keys preserved
        assert "living_brain" in snap and "memory" in snap and "language_cortex" in snap
    finally:
        brain.shutdown()
