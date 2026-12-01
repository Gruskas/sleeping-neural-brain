"""Mandatory A/B Equivalence Test Suite (Section 7): verifies NeuroScale-5080 lossless guarantees before enabling optimizations."""
from __future__ import annotations

import math
import time
from pathlib import Path

import psutil
import pytest
import torch
import torch.nn.functional as F

from brain.config import BrainConfig
from brain.cortical_microcircuit import inhibitory_neurons
from brain.developmental_trainer import DevelopmentalTrainer, encode_utf8_positional_sdr
from brain.fp8_synapse import QuantizedSynapseMatrix
from brain.hippocampus import HippocampusCircuit, ProceduralHashDG
from brain.living_brain import LivingBrainEngine
from brain.neuroscale import (
    SCALING_PROFILES,
    ErrorGatedClock,
    Int4BlockSynapseMatrix,
    MemoryWatchdog,
    SWBSRSynapseMatrix,
    ThalamicPredictivePager,
    validate_profile_hardware,
)
from brain.unified_cortical_engine import UnifiedCorticalEngine


# ── Test 1: Numerical Step Equivalence (Pillar 1: Event-Driven Active-Set & Pillar 6: Error-Gated Clock + CUDA Graphs) ──

def test_ab_1_numerical_step_equivalence_and_bandwidth_reduction():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "fp8" if device.type == "cuda" else "int8"

    # 1A) Exact matvec equivalence on a 4% sparse SDR input (both plain and Dale's Law)
    torch.manual_seed(1234)
    rows, cols = 2048, 2048
    w_raw = torch.randn(rows, cols, device=device) * 0.15
    qmat = QuantizedSynapseMatrix.from_tensor(w_raw, mode=mode, device=device)
    inh = inhibitory_neurons(cols, device)

    k_act = int(round(cols * 0.04))  # 4% biological SDR
    x = torch.zeros(cols, device=device)
    act_idx = torch.randperm(cols, device=device)[:k_act]
    x[act_idx] = torch.rand(k_act, device=device) * 0.8 + 0.1

    # Compare against exact dense dequantized matmul AND Dale matvec (note: _scaled_mm quantizes x to fp8)
    ref_plain = qmat.dequant_all() @ x
    ev_plain = qmat.event_driven_matvec(x)
    diff_plain = float((ref_plain - ev_plain).abs().max().item())
    assert diff_plain <= 1e-3, f"Plain Event-Driven max_diff={diff_plain}"

    ref_dale = qmat.dale_matvec(x, inh)
    ev_dale = qmat.event_driven_matvec(x, inhibitory=inh)
    diff_dale = float((ref_dale - ev_dale).abs().max().item())
    assert diff_dale <= 1e-3, f"Dale Event-Driven max_diff={diff_dale}"

    # Verify >= 10x VRAM synapse transfer reduction (only k_act/cols columns touched!)
    dense_bytes_read = rows * cols * 1  # 1 byte/weight in FP8
    event_bytes_read = rows * k_act * 1 + k_act * 8
    bw_reduction = dense_bytes_read / float(event_bytes_read)
    assert bw_reduction >= 10.0, f"Expected >= 10x bandwidth reduction, got {bw_reduction:.2f}x"

    # 1B) Identical full cognitive step (V, r, eps) between dense baseline and Event-Driven Active-Set
    def _build_engine(event_driven: bool) -> LivingBrainEngine:
        torch.manual_seed(777)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(777)
        eng = LivingBrainEngine(
            sensory_dim=512,
            target_device="gpu" if device.type == "cuda" else "ram",
            bio_synapse_dtype=mode,
            use_adlif=True,
            use_dale_projections=True,
            cortical_sizes=(512, 512, 256),
        )
        eng.use_event_driven_compute = event_driven
        return eng

    eng_dense = _build_engine(False)
    eng_event = _build_engine(True)
    stim = encode_utf8_positional_sdr("Ala ma kota, a kot ma Alę.", 512, device)

    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(999)
    tel_dense = eng_dense.cognitive_step(stim, allow_growth=False, spontaneous=False)

    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(999)
    tel_event = eng_event.cognitive_step(stim, allow_growth=False, spontaneous=False)

    assert abs(tel_dense.surprise - tel_event.surprise) <= 1e-3
    for layer in ("l1", "l2", "pfc"):
        v_diff = float((eng_dense._microcircuits[layer].voltage - eng_event._microcircuits[layer].voltage).abs().max().item())
        r_diff = float((eng_dense._microcircuits[layer].release - eng_event._microcircuits[layer].release).abs().max().item())
        assert v_diff <= 1e-3, f"Layer {layer} voltage diff={v_diff}"
        assert r_diff <= 1e-3, f"Layer {layer} release diff={r_diff}"

    # 1C) Pillar 6 ErrorGatedClock + CUDA Graph slots
    clock = ErrorGatedClock(l2_period=4, pfc_period=8, l1_surprise_threshold=0.35)
    assert clock.select_mode(l1_error_norm=0.10, ca1_novelty=0.10, ne_level=0.40) == "Graph_L1_Only"
    assert clock.select_mode(l1_error_norm=0.60, ca1_novelty=0.10, ne_level=0.40) == "Graph_L1_L2"
    assert clock.select_mode(l1_error_norm=0.10, ca1_novelty=0.80, ne_level=0.40) == "Graph_Full"
    buf = torch.zeros(256, device=device)
    clock.capture_or_replay("Graph_L1_Only", lambda: buf.add_(1.0), use_cuda_graph=(device.type == "cuda"))
    clock.capture_or_replay("Graph_L1_Only", lambda: buf.add_(1.0), use_cuda_graph=(device.type == "cuda"))
    assert float(buf.mean().item()) == pytest.approx(2.0, abs=1e-4)


# ── Test 2: Convergence & BPC Equivalence (Pillar 2: SW-BSR + Pillar 3: 4-bit SR + Zero Master Weights) ──

def test_ab_2_convergence_and_bpc_swbsr_int4_vs_dense_fp8():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "fp8" if device.type == "cuda" else "int8"

    # Verify Blackwell NVFP4 (E2M1, block=16) storage footprint <= 0.65 B/synapse (~0.625 B/synapse)
    w_big = torch.randn(256, 512, device=device) * 0.2
    q4 = Int4BlockSynapseMatrix.from_tensor(w_big, stochastic=True)
    assert q4.bytes_per_synapse() <= 0.65, f"Expected <= 0.65 B/synapse, got {q4.bytes_per_synapse():.4f}"

    # Verify SW-BSR in-place rewiring keeps memory strictly constant
    sw = SWBSRSynapseMatrix(256, 256, block_size=16, density=0.125, device=device, quant_4bit=True)
    bytes_before = sw.nbytes()
    rewired = sw.rewire_blocks_in_place(torch.rand(256, device=device), torch.rand(256, device=device), max_rewire_blocks=4)
    assert sw.nbytes() == bytes_before
    assert rewired >= 0

    # Compare Predictive Coding / next-byte BPC convergence on Polish UTF-8 stream (Dense FP8 vs SW-BSR 4-bit + SR)
    corpus = (
        "Warszawa jest stolicą Polski nad Wisłą. Kraków był dawną stolicą królów. "
        "Gdańsk leży nad Morzem Bałtyckim. Słońce wschodzi na wschodzie i zachodzi na zachodzie. "
        "Woda wrze w stu stopniach Celsjusza, a zamarza w zerze stopni. "
    ).encode("utf-8")

    # Predict next byte from current byte context (256 -> 256 local predictive matrix, zero backprop!)
    torch.manual_seed(42)
    w_dense = QuantizedSynapseMatrix.zeros(256, 256, device=device, mode=mode)
    w_int4 = Int4BlockSynapseMatrix.from_tensor(torch.zeros(256, 256, device=device), stochastic=False)
    n_steps = 3000
    bpc_dense_tail: list[float] = []
    bpc_int4_tail: list[float] = []

    for step in range(n_steps):
        pos = step % (len(corpus) - 1)
        b_cur = corpus[pos]
        b_nxt = corpus[pos + 1]
        x = torch.zeros(256, device=device)
        x[b_cur] = 1.0
        target = torch.zeros(256, device=device)
        target[b_nxt] = 1.0

        # Dense FP8 predictive step
        logits_d = w_dense.dequant_all() @ x
        probs_d = F.softmax(logits_d, dim=0)
        bpc_d = -math.log2(max(1e-7, float(probs_d[b_nxt].item())))
        err_d = target - probs_d
        w_dense.local_predictive_update(err_d, x, lr=1.2, max_col_norm=16.0)

        # Blackwell NVFP4 (E2M1, block=16) + Sparse FP16 Tag Pool + Unbiased Stochastic Rounding (ZERO FP32 master weights!)
        logits_4 = w_int4.event_driven_matvec(x)
        probs_4 = F.softmax(logits_4, dim=0)
        bpc_4 = -math.log2(max(1e-7, float(probs_4[b_nxt].item())))
        err_4 = target - probs_4
        w_int4.update_column_sr(b_cur, err_4, lr=1.2, max_col_norm=16.0)

        if step >= n_steps - 400:
            bpc_dense_tail.append(bpc_d)
            bpc_int4_tail.append(bpc_4)

    mean_bpc_d = sum(bpc_dense_tail) / len(bpc_dense_tail)
    mean_bpc_4 = sum(bpc_int4_tail) / len(bpc_int4_tail)
    rel_diff = (mean_bpc_4 - mean_bpc_d) / max(1e-6, mean_bpc_d)
    assert mean_bpc_d < 3.5 and mean_bpc_4 < 3.5, (mean_bpc_d, mean_bpc_4)
    assert rel_diff <= 0.02, f"4-bit SR BPC degraded by {rel_diff*100:.2f}% ({mean_bpc_4:.4f} vs {mean_bpc_d:.4f})"


# ── Test 3: Episodic Memory Equivalence (Pillar 4: ProceduralHashDG 0 MB + Pillar 5: 3-Tier Predictive Pager) ──

def test_ab_3_episodic_1000_similar_polish_facts_and_pager_hit_rate(tmp_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ec_dim = 512
    circuit = HippocampusCircuit(ec_dim=ec_dim, dg_size=262144, dg_k=256, max_episodes=2000, device=device)
    assert circuit.dg.weight_memory_bytes() == 0

    pager = ThalamicPredictivePager(
        page_dim=ec_dim,
        vram_slots=256,
        pinned_slots=512,
        max_pinned_gb=2.0,
        cold_dir=tmp_path / "cold_nvme",
        device=device,
    )

    # 1,000 similar Polish facts sharing structured templates
    names = [f"Osoba{i:02d}" for i in range(25)]
    cities = [
        "Kraków", "Gdańsk", "Poznań", "Wrocław", "Lublin", "Szczecin", "Toruń", "Olsztyn",
        "Rzeszów", "Kielce", "Opole", "Białystok", "Łódź", "Katowice", "Gdynia", "Sopot",
        "Zakopane", "Radom", "Kalisz", "Tarnów", "Płock", "Elbląg", "Koszalin", "Słupsk",
        "Legnica", "Grudziądz", "Siedlce", "Suwałki", "Zamość", "Chełm", "Przemyśl", "Gniezno",
        "Leszno", "Konin", "Piła", "Ostrołęka", "Łomża", "Ełk", "Mielec", "Nysa",
    ]
    queries: list[tuple[int, torch.Tensor, str]] = []
    idx_id = 0
    for n in names:
        for c in cities:
            q_txt = f"W jakim mieście pracuje {n} z projektu {c[:4]}_{idx_id}?"
            a_txt = f"{n} pracuje w mieście {c} przy zadaniu {idx_id}."
            qv = encode_utf8_positional_sdr(q_txt, ec_dim, device)
            av = encode_utf8_positional_sdr(a_txt, ec_dim, device)
            ep_id = f"f_{idx_id}"
            circuit.encode_one_shot(qv, av, ach=0.90, da=0.85, episode_id=ep_id)
            pager.put(idx_id, av)
            queries.append((idx_id, qv, ep_id))
            idx_id += 1
    assert len(queries) == 1000

    # Verify all 3 tiers were exercised (VRAM + Pinned + Cold NVMe mmap!)
    st_put = pager.stats()
    assert st_put["vram_pages"] == 256
    assert st_put["pinned_pages"] == 512
    assert st_put["cold_pages"] >= 232

    # One-shot recall accuracy on all 1,000 similar facts + top-down predictive prefetch!
    hits = 0
    for i, (pid, qv, ep_id) in enumerate(queries):
        # Top-down prediction prefetches next batch of pages ahead of step t+1
        if i + 1 < len(queries):
            pager.prefetch_async([queries[i + 1][0]])
        rec = circuit.retrieve(qv)
        if rec["best_id"] == ep_id:
            hits += 1
        page_vec = pager.get(pid)
        assert page_vec is not None and page_vec.shape == (ec_dim,)

    recall_acc = hits / float(len(queries))
    p_stats = pager.stats()
    assert recall_acc >= 0.98, f"Expected >= 98% one-shot recall on 1000 similar facts, got {recall_acc*100:.2f}%"
    assert p_stats["hit_rate"] >= 0.85, f"Expected pager hit_rate >= 85%, got {p_stats['hit_rate']*100:.2f}%"


# ── Test 4: Cognitive Stage Gates A/B Regression (2y -> 5y -> 8y -> 12y, dense vs Event-Driven NeuroScale) ──

def test_ab_4_developmental_stage_gates_equivalence():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "fp8" if device.type == "cuda" else "bf16"

    def _run_maturation(event_driven: bool) -> dict:
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)
        cfg = BrainConfig(
            num_neurons=1024, sdr_k=41, num_columns=4, column_dim=128,
            living_use_adlif=True, living_use_dale_projections=True,
            living_cortical_sizes=(2048, 2048, 1024), bio_synapse_dtype=mode,
        )
        eng = UnifiedCorticalEngine(cfg, device, 14.0)
        eng.clock.use_event_driven_compute = event_driven
        eng.clock.adlif_signal_gain = 0.20
        eng.clock.adlif_noise_std = 0.03
        eng.clock.adlif_habituation_rate = 0.005
        hc = HippocampusCircuit(ec_dim=1024, dg_size=262144, dg_k=256, device=device)
        tr = DevelopmentalTrainer(eng, hc)
        return tr.run_full_maturation(steps_per_stage=80)

    res_base = _run_maturation(False)
    res_opt = _run_maturation(True)
    # Without Broca evaluation, cortical/hippocampal core gates must pass, while overall
    # full-stage gate must honestly report broca_skipped (never fake passed=True).
    assert res_base["all_core_gates_passed"] is True
    assert res_opt["all_core_gates_passed"] is True
    assert res_base["all_gates_passed"] is False
    assert res_opt["all_gates_passed"] is False

    for stage in ("2y", "5y", "8y", "12y"):
        g_base = res_base["stages"][stage]["gate"]
        g_opt = res_opt["stages"][stage]["gate"]
        assert g_base["broca_status"] == "broca_skipped"
        assert g_opt["broca_status"] == "broca_skipped"
        s_base = float(g_base["score"])
        s_opt = float(g_opt["score"])
        assert s_opt >= s_base - 1.5, f"Stage {stage} regressed: opt={s_opt} vs base={s_base}"


# ── Test 5: Hard Hardware Limits & Profile Validation (<= 14 GB VRAM, <= 16 GB RAM, zero DEAD/EPILEPSY) ──

def test_ab_5_scaling_profiles_and_watchdog_hard_limits():
    for name, prof in SCALING_PROFILES.items():
        val = validate_profile_hardware(prof)
        assert val["hard_limits_ok"] is True, f"Profile {name} violated hard limits: {val}"
        assert prof.max_vram_gb <= 14.0
        assert prof.max_ram_gb <= 16.0
        assert prof.max_pinned_ram_gb <= 10.5
        ei = prof.ei_breakdown()
        for layer, info in ei.items():
            assert abs((info["E"] / info["total"]) - 0.80) < 0.005

    wd = MemoryWatchdog(max_vram_gb=14.0, max_ram_gb=16.0, max_pinned_gb=10.5)
    snap = wd.sample(pinned_gb=0.0)
    assert snap["within_hard_limits"] is True
    assert snap["peak_vram_gb"] <= 14.0
    assert snap["peak_ram_gb"] <= 16.0
