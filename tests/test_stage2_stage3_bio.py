"""Tests for Stage 2 (NeuromodulatorBus + 3-factor CUDA plasticity) & Stage 3 (EC->DG->CA3->CA1 + ThalamoBasalLoop)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from brain.basal_ganglia import ACTION_SILENCE, ACTION_SPEAK, ACTION_THINK, ThalamoBasalLoop
from brain.cortical_microcircuit import inhibitory_neurons
from brain.fp8_synapse import QuantizedSynapseMatrix
from brain.hippocampus import HippocampusCircuit, ProceduralHashDG
from brain.living_brain import LivingBrainEngine
from brain.plasticity import NeuromodulatorBus, SparseEligibilityTracePool, ThreeFactorPlasticity


def _utf8_hash_vec(text: str, dim: int, device: torch.device) -> torch.Tensor:
    """Deterministic byte-ngram UTF-8 projection (tokenless, zero BPE) for cortical & hippocampal tests."""
    raw = text.encode("utf-8")
    v = torch.zeros((dim,), device=device, dtype=torch.float32)
    for i, b in enumerate(raw):
        v[(b * 131 + i * 17) % dim] += 1.0
        if i + 1 < len(raw):
            bg = (b << 8) | raw[i + 1]
            v[(bg * 2654435761) % dim] += 1.5
        if i + 2 < len(raw):
            tg = (b << 16) | (raw[i + 1] << 8) | raw[i + 2]
            v[(tg * 40503) % dim] += 2.0
    return F.normalize(v, dim=0, eps=1e-6)


def test_neuromodulator_bus_4_channels_and_age_stages():
    bus = NeuromodulatorBus()
    bus.set_age_stage("2y")
    assert bus.serotonin == 0.20 and bus.max_think_steps == 1
    bus.set_age_stage("12y")
    assert bus.serotonin == 0.80 and bus.max_think_steps >= 4

    # High surprise jump triggers NE boost
    bus.update(free_energy=0.95, ca1_novelty=0.9, intrinsic_curiosity=0.4)
    assert bus.noradrenaline > 0.7
    assert bus.acetylcholine > 0.6

    # Free energy drop boosts DA
    da_before = bus.dopamine
    bus.update(free_energy=0.15, ca1_novelty=0.1, intrinsic_curiosity=0.8)
    assert bus.dopamine >= da_before

    # REM physiology: high ACh, low NE & 5-HT
    for _ in range(10):
        bus.update(free_energy=0.3, sleep_phase="REM")
    assert bus.acetylcholine > 0.85
    assert bus.noradrenaline < 0.25
    assert bus.serotonin < 0.25


def test_three_factor_sparse_cuda_dale_and_rewiring():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "fp8" if device.type == "cuda" else "int8"
    w_init = torch.randn(128, 256, device=device) * 0.1
    inh = inhibitory_neurons(256, device)
    # Initialize honoring Dale's Law signs
    w_dale = w_init.abs() * torch.where(inh, -1.0, 1.0).unsqueeze(0)
    qmat = QuantizedSynapseMatrix.from_tensor(w_dale, mode=mode, device=device)

    pool = SparseEligibilityTracePool(capacity=2048, device=device)
    post = torch.zeros(128, device=device)
    pre = torch.zeros(256, device=device)
    post[:8] = 0.8
    pre[:12] = 0.7
    n_rec = pool.record_coactivation(post, pre, alpha=0.5, tag_boost=1.5)
    assert n_rec == 96

    updated = ThreeFactorPlasticity.consolidate_pool(
        qmat, pool, modulator=1.2, lr=0.15, oja_lambda=0.04,
        post_activity=post, inhibitory_mask=inh, clamp_max=1.5,
    )
    assert updated == 96
    # Verify Dale's Law sign preservation on updated synapses
    w_after = qmat.dequant_all()
    assert (w_after[:, inh] <= 1e-6).all()
    assert (w_after[:, ~inh] >= -1e-6).all()

    # Prune heavily then verify structural rewiring restores synapses inside constant budget
    qmat.apply_shy_prune(downscale=0.5, eps=0.5)
    rewired = ThreeFactorPlasticity.rewire_after_shy(qmat, pool, max_rewire=64, inhibitory_mask=inh)
    assert rewired > 0
    w_rew = qmat.dequant_all()
    assert (w_rew[:, inh] <= 1e-6).all()
    assert (w_rew[:, ~inh] >= -1e-6).all()


def test_stage2_free_energy_drop_on_polish_utf8_no_grad():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    engine = LivingBrainEngine(
        sensory_dim=512,
        target_device="gpu" if device.type == "cuda" else "ram",
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
        use_adlif=True,
        use_dale_projections=True,
        cortical_sizes=(512, 384, 256),
    )
    engine.adlif_signal_gain = 0.20
    engine.adlif_noise_std = 0.03
    engine.adlif_habituation_rate = 0.005

    sentences = [
        "Warszawa jest stolicą Polski nad rzeką Wisłą.",
        "Kot pije ciepłe mleko z białej miseczki.",
        "Słońce świeci jasno na błękitnym niebie.",
        "Pies biegnie szybko przez zielony park.",
    ]
    vecs = [_utf8_hash_vec(s, 512, engine.device) for s in sentences]

    early_fe: list[float] = []
    late_fe: list[float] = []
    for step in range(160):
        v = vecs[step % len(vecs)]
        tel = engine.cognitive_step(v, allow_growth=False, spontaneous=False)
        if step < 20:
            early_fe.append(tel.surprise)
        elif step >= 140:
            late_fe.append(tel.surprise)

    assert sum(late_fe) / len(late_fe) < sum(early_fe) / len(early_fe), (
        sum(early_fe) / len(early_fe), sum(late_fe) / len(late_fe)
    )
    # Confirm zero autograd graph anywhere in living cortex
    for p in (engine.state_l1, engine.state_l2, engine.state_l3, engine.state_assoc):
        assert not p.requires_grad


def test_stage3_procedural_dg_and_oneshot_recall_similar_facts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dg = ProceduralHashDG(dg_size=262144, dg_k=256)
    assert dg.weight_memory_bytes() == 0

    ec_dim = 1024
    circuit = HippocampusCircuit(ec_dim=ec_dim, dg_size=262144, dg_k=256, device=device)

    # 60 highly similar Polish facts sharing the same syntactic template ("Osoba X mieszka w mieście Y.")
    cities = [
        "Krakowie", "Gdańsku", "Poznaniu", "Wrocławiu", "Lublinie", "Szczecinie",
        "Toruniu", "Olsztynie", "Rzeszowie", "Kielcach", "Opolu", "Białymstoku",
    ]
    names = ["Anna", "Piotr", "Marek", "Kasia", "Tomasz"]
    facts: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for n in names:
        for c in cities:
            q_txt = f"Gdzie mieszka {n} z działu {c[:3]}?"
            a_txt = f"{n} mieszka w mieście {c}."
            q_v = _utf8_hash_vec(q_txt, ec_dim, device)
            a_v = _utf8_hash_vec(a_txt, ec_dim, device)
            res = circuit.encode_one_shot(q_v, a_v, ach=0.85, da=0.8, episode_id=f"{n}_{c}")
            assert res["encoded"]
            facts.append((q_v, a_v, f"{n}_{c}"))

    # Check one-shot recall accuracy & low CA1 novelty on seen facts
    hits = 0
    seen_novelties: list[float] = []
    for q_v, _, ep_id in facts:
        rec = circuit.retrieve(q_v)
        if rec["best_id"] == ep_id:
            hits += 1
        seen_novelties.append(rec["ca1_novelty"])
    recall_acc = hits / len(facts)
    assert recall_acc >= 0.98, f"Expected >= 98% one-shot recall, got {recall_acc:.3f}"
    assert sum(seen_novelties) / len(seen_novelties) < 0.25

    # Unseen OOD fact -> high CA1 novelty!
    unseen_q = _utf8_hash_vec("Jaka jest temperatura na powierzchni księżyca Tytan w kelwinach?", ec_dim, device)
    unseen_rec = circuit.retrieve(unseen_q)
    assert unseen_rec["ca1_novelty"] > 0.65, f"Expected high CA1 novelty on OOD, got {unseen_rec['ca1_novelty']}"


def test_stage3_thalamo_basal_loop_d1_d2_and_atonia():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bg = ThalamoBasalLoop(device=device)
    pfc = torch.randn(256, device=device) * 0.1

    # 1) Known fact (high CA3 confidence, low CA1 novelty, low free energy) -> SPEAK
    dec_speak = bg.decide(
        pfc_state=pfc, free_energy=0.15, ca1_novelty=0.10, ca3_confidence=0.90,
        da=0.80, serotonin_5ht=0.30, ach=0.40, ne=0.40, think_step=1, max_think_steps=2,
        sensory_coherence=0.95, allow_think=False,
    )
    assert dec_speak.action == ACTION_SPEAK
    assert dec_speak.thalamic_gates["broca"] == 1.0

    # 2) Unknown OOD query (high CA1 novelty, high free energy, low CA3 confidence) -> SILENCE (honest "nie wiem")
    dec_silence = bg.decide(
        pfc_state=pfc, free_energy=0.85, ca1_novelty=0.92, ca3_confidence=0.08,
        da=0.20, serotonin_5ht=0.65, ach=0.85, ne=1.40, think_step=2, max_think_steps=2,
        sensory_coherence=0.80, allow_think=False,
    )
    assert dec_silence.action == ACTION_SILENCE
    assert dec_silence.d2_nogo > dec_silence.d1_go
    assert dec_silence.thalamic_gates["broca"] == 0.0

    # 3) High 5-HT patience on first step with moderate uncertainty -> THINK
    dec_think = bg.decide(
        pfc_state=pfc, free_energy=0.55, ca1_novelty=0.45, ca3_confidence=0.45,
        da=0.50, serotonin_5ht=0.85, ach=0.55, ne=0.60, think_step=0, max_think_steps=4,
        sensory_coherence=0.90, allow_think=True,
    )
    assert dec_think.action == ACTION_THINK

    # 4) REM motor atonia strictly blocks SPEAK
    dec_rem = bg.decide(
        pfc_state=pfc, free_energy=0.10, ca1_novelty=0.10, ca3_confidence=0.95,
        da=0.90, serotonin_5ht=0.12, ach=0.90, ne=0.12, motor_atonia=True, allow_think=True,
    )
    assert dec_rem.action != ACTION_SPEAK
    assert dec_rem.thalamic_gates["broca"] == 0.0

    # 5) Local DA learning shifts D1/D2 weights without backprop
    w_d1_before = bg.w_d1.clone()
    bg.update_from_outcome(ACTION_SPEAK, reward_da=-0.8, lr=0.1)
    assert not torch.equal(bg.w_d1, w_d1_before)
    assert not bg.w_d1.requires_grad and not bg.w_d2.requires_grad
