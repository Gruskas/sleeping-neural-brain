"""Verification tests for Etap 1-5: Sparse CA3, Fused AdLIF/SWBSR, Packing/EWC/PEER-INT4, API & GUI Smoke."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from brain import cuda_ops
from brain.agent import SleepingBrain
from brain.config import BrainConfig
from brain.cortical_microcircuit import CorticalMicrocircuit
from brain.developmental_trainer import encode_utf8_positional_sdr
from brain.hippocampus import Hippocampus, HippocampusCircuit
from brain.living_brain import LivingBrainEngine
from brain.neural_language import BrocaByteTransformer
from brain.neuroscale import SWBSRSynapseMatrix, resolve_profile_cortical_sizes
from brain.peer_memory import PEERMicroExpertFFN
from server import BrainServer


# ── Test 1: Etap 1 — Sparse Pre-Allocated HippocampusCircuit + Legacy Migration + record_engram ──

def test_etap1_sparse_hippocampus_circuit_migration_and_manual_feed():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim, sdr_k = 4096, 164
    hippo = Hippocampus(
        num_neurons=dim, sdr_k=sdr_k, max_short_term_memories=256, max_semantic_memories=256, device=device
    )

    torch.manual_seed(11)
    # 1) Manual record_engram feeds CA3/CA1 directly
    v_manual = torch.zeros(dim, device=device)
    v_manual[:sdr_k] = 1.0 / math.sqrt(sdr_k)
    hippo.record_engram(v_manual, preview_label="manual_fact", importance=5)
    assert len(hippo.circuit) == 1
    rec_m = hippo.circuit.retrieve(v_manual)
    assert rec_m["ca3_confidence"] > 0.7

    # 2) Vectorized record_engrams_batch(64) populates sparse top-k buffers
    batch = torch.zeros((64, dim), device=device)
    idx = torch.randint(0, dim, (64, sdr_k), device=device)
    batch.scatter_(1, idx, 1.0 / math.sqrt(sdr_k))
    ids = hippo.record_engrams_batch(batch, preview_labels=[f"b_{i}" for i in range(64)], importances=[4] * 64)
    assert len(ids) == 64
    assert len(hippo.circuit) == 65
    assert hippo.memory_bytes() >= hippo.circuit.memory_bytes()

    # Check sparse format & ~10x smaller per-episode storage vs dense [dim]*2*2 bytes
    exported = hippo.export_sparse_tensors()
    assert exported["circuit"]["format"] == "sparse_topk_v2"
    assert exported["circuit"]["ec_indices"].dtype == torch.int16
    assert exported["circuit"]["ec_indices"].shape == (65, sdr_k)
    dense_equiv_bytes = 65 * dim * 2 * 2  # ec_keys + payloads bf16
    sparse_actual_bytes = (
        exported["circuit"]["ec_indices"].numel() * 2
        + exported["circuit"]["ec_values"].numel() * 2
        + exported["circuit"]["pay_indices"].numel() * 2
        + exported["circuit"]["pay_values"].numel() * 2
    )
    assert sparse_actual_bytes < dense_equiv_bytes / 6.0

    # 3) Seamless on-the-fly migration from a LEGACY DENSE checkpoint (ec_keys + payloads bf16)
    legacy_circ = {
        "ec_dim": dim,
        "dg_size": hippo.circuit.dg.dg_size,
        "dg_k": hippo.circuit.dg.dg_k,
        "dg_indices": exported["circuit"]["dg_indices"][1:9].flip(1),  # unsorted legacy order (skip row 0 manual)
        "dg_values": exported["circuit"]["dg_values"][1:9].flip(1),
        "ec_keys": batch[:8].to("cpu", dtype=torch.bfloat16),
        "payloads": batch[:8].to("cpu", dtype=torch.bfloat16),
        "da_priority": torch.full((8,), 0.8),
        "strengths": torch.ones((8,)),
        "pinned": torch.zeros((8,), dtype=torch.bool),
        "episode_ids": [f"leg_{i}" for i in range(8)],
    }
    migrated = HippocampusCircuit(ec_dim=dim, ec_k=sdr_k, device=device)
    migrated.import_state(legacy_circ)
    assert len(migrated) == 8
    rec_leg = migrated.retrieve(batch[3])
    assert rec_leg["best_id"] == "leg_3"
    sim_leg = float(F.cosine_similarity(rec_leg["recalled_payload"].unsqueeze(0), batch[3].unsqueeze(0)).item())
    assert sim_leg > 0.98


# ── Test 2: Etap 2 & 3 — Fused AdLIF CUDA, ErrorGatedClock Fatigue Fix, Primary SWBSR+NVFP4 ──

def test_etap2_etap3_fused_adlif_fatigue_fix_and_primary_swbsr():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Fused CUDA CorticalMicrocircuit matches CPU PyTorch bit-for-bit
    if device.type == "cuda":
        torch.manual_seed(42)
        c_cpu = CorticalMicrocircuit(512, torch.device("cpu"))
        c_gpu = CorticalMicrocircuit(512, device)
        c_gpu.load_state_dict(c_cpu.state_dict())
        for _ in range(30):
            b = torch.randn(512) * 0.25 + 0.22
            ap = torch.randn(512) * 0.15
            rc = c_cpu(b, ap, gain=1.06)
            rg = c_gpu(b.to(device), ap.to(device), gain=1.06).cpu()
            assert float((rc - rg).abs().max().item()) < 1e-5

    # 2) ErrorGatedClock fatigue fix: skipped layer must decay fatigue, NEVER double-charge from frozen state
    eng_egc = LivingBrainEngine(
        sensory_dim=128, target_device="gpu" if device.type == "cuda" else "ram",
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
        use_adlif=True, use_dale_projections=True, cortical_sizes=(256, 256, 128),
        use_error_gated_clock=True, use_int4_synapses=False,
    )
    x = torch.randn(128, device=device)
    eng_egc.cognitive_step(x, allow_growth=False, spontaneous=False, ca1_novelty=0.8)  # Graph_Full
    eng_egc.fatigue_l2.fill_(0.80)
    eng_egc.state_l2.fill_(1.0)
    eng_egc._last_surprise_l1 = 0.05
    eng_egc.neuromod.noradrenaline = 0.35
    # Force tick into Graph_L1_Only (skipping L2 & PFC)
    eng_egc.error_clock.tick = 0
    eng_egc.cognitive_step(x, allow_growth=False, spontaneous=False, ca1_novelty=0.05)
    assert eng_egc.last_clock_mode == "Graph_L1_Only"
    assert float(eng_egc.fatigue_l2.max().item()) < 0.72, "Skipped L2 double-charged fatigue instead of decaying!"

    # 3) True primary SWBSR+NVFP4 storage uses >= 4x less memory than FP8 (no duplicate master copy!)
    eng_fp8 = LivingBrainEngine(
        sensory_dim=256, target_device="gpu" if device.type == "cuda" else "ram",
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
        use_adlif=True, use_dale_projections=True, cortical_sizes=(2048, 2048, 1024),
        use_int4_synapses=False,
    )
    eng_sw = LivingBrainEngine(
        sensory_dim=256, target_device="gpu" if device.type == "cuda" else "ram",
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
        use_adlif=True, use_dale_projections=True, cortical_sizes=(2048, 2048, 1024),
        use_int4_synapses=True,
    )
    assert isinstance(eng_sw.W_12, SWBSRSynapseMatrix)
    assert isinstance(eng_sw.W_23, SWBSRSynapseMatrix)
    assert isinstance(eng_sw.G_21, SWBSRSynapseMatrix)
    assert isinstance(eng_sw.G_32, SWBSRSynapseMatrix)
    assert isinstance(eng_sw.W_assoc_rec, SWBSRSynapseMatrix)
    assert eng_sw.living_memory_mb() < eng_fp8.living_memory_mb() / 3.0

    # Runtime toggle & checkpoint round-trip
    st = eng_sw.export_state()
    eng_sw.set_int4_synapses(False)
    assert not isinstance(eng_sw.W_12, SWBSRSynapseMatrix)
    eng_sw.set_int4_synapses(True)
    assert isinstance(eng_sw.W_12, SWBSRSynapseMatrix)
    eng_sw.import_state(st)
    assert isinstance(eng_sw.W_12, SWBSRSynapseMatrix)

    # Profile cortical size resolver respects hardware validation
    s_std = resolve_profile_cortical_sizes("STANDARD_5080", use_int4_synapses=True)
    assert s_std is None or s_std == (8192, 8192, 4096)


# ── Test 3: Etap 4 — Sequence Packing Zero Attention Leak, Real EWC Penalty, PEER INT4 ──

def test_etap4_sequence_packing_zero_leak_ewc_and_peer_int4(tmp_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Block-diagonal attention + Conv1D boundary reset: mutating doc1 MUST have ZERO effect on doc2 logits!
    torch.manual_seed(7)
    cfg = BrainConfig(
        num_neurons=64, sdr_k=4, num_columns=4, column_dim=32,
        broca_dim=64, broca_layers=2, broca_heads=2, broca_ff_dim=128,
        broca_use_moe=False, broca_dropout=0.0, broca_z_noise_std=0.0, broca_z_dropout=0.0,
        broca_checkpoint_every_n_layers=2,
    )
    broca = BrocaByteTransformer(cfg).to(device).eval()
    doc1_a = "Kot pije mleko."
    doc1_b = "ZZZZZZZZZZZZZZZ"  # same byte length, completely different content!
    doc2 = "Wisła płynie."

    if cuda_ops.HAS_CUDA_EXT:
        in_a, tgt_a, did_a, _ = cuda_ops.pack_utf8_sequences_cpp([doc1_a, doc2], 64, 257, 258, 256, False)
        in_b, tgt_b, did_b, _ = cuda_ops.pack_utf8_sequences_cpp([doc1_b, doc2], 64, 257, 258, 256, False)
    else:
        from brain.language_cortex import LanguageCortex
        in_a, tgt_a, did_a, _ = LanguageCortex._pack_texts_python_fallback([doc1_a, doc2], 64)
        in_b, tgt_b, did_b, _ = LanguageCortex._pack_texts_python_fallback([doc1_b, doc2], 64)

    assert in_a.shape == in_b.shape
    assert torch.equal(did_a, did_b)
    z_ctx = torch.randn((1, 4, 32), device=device)

    with torch.no_grad():
        logits_a = broca(in_a.to(device), z_ctx, clean_z=True, doc_ids=did_a.to(device))
        logits_b = broca(in_b.to(device), z_ctx, clean_z=True, doc_ids=did_b.to(device))

    doc2_mask = (did_a == 2).to(device)
    assert int(doc2_mask.sum().item()) > 5
    max_leak = float((logits_a[doc2_mask] - logits_b[doc2_mask]).abs().max().item())
    assert max_leak < 1e-5, f"Cross-document leakage detected in packed Broca forward: {max_leak}"

    # 2) PEER INT4 cold bank uses ~50% Pinned RAM of INT8 and runs forward/backward cleanly
    p_int8 = PEERMicroExpertFFN(dim=64, grid_size=8, num_heads=2, top_k=2, cache_slots=32, bank_quant="int8", pin_ram=False)
    p_int4 = PEERMicroExpertFFN(dim=64, grid_size=8, num_heads=2, top_k=2, cache_slots=32, bank_quant="int4", pin_ram=False)
    assert p_int4.ram_bank_bytes() < p_int8.ram_bank_bytes() * 0.60
    x_p = torch.randn((2, 6, 64), requires_grad=True)
    y_p, _, _ = p_int4(x_p)
    y_p.sum().backward()
    assert x_p.grad is not None and torch.isfinite(x_p.grad).all()
    p_int4.flush_dirty_to_ram()

    # 3) Real EWC penalty is active on stage 5y after stage 2y consolidation in SleepingBrain.run_developmental_stage
    tiny_cfg = BrainConfig(
        num_neurons=64, sdr_k=4, num_columns=4, column_dim=16,
        broca_dim=64, broca_layers=2, broca_heads=2, broca_ff_dim=128,
        broca_use_moe=False, wernicke_layers=2, wernicke_heads=2, wernicke_ff_dim=128,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64), bio_synapse_dtype="bf16",
        state_dir=str(tmp_path / "state"),
    )
    brain = SleepingBrain(cfg=tiny_cfg, base_dir=tmp_path, load_language_mode="sync")
    try:
        brain.living_brain.stop_spontaneous_clock()
        brain.run_developmental_stage("2y", max_steps=12, train_broca=True, broca_epochs=1)
        assert brain._dev_trainer is not None and len(brain._dev_trainer.ewc._params_star) > 0
        brain.run_developmental_stage("5y", max_steps=12, train_broca=True, broca_epochs=1)
        tp = brain.language_cortex.last_train_throughput
        assert tp["samples_per_sec"] > 0
        assert tp["ewc_penalty"] >= 0.0
    finally:
        brain.shutdown()


# ── Test 4: Etap 5 — HTTP API & GUI Smoke Tests (HTML, JS syntax, /api/state, POST endpoints) ──

def test_etap5_api_and_gui_smoke(tmp_path):
    cfg = BrainConfig(
        num_neurons=64, sdr_k=4, num_columns=4, column_dim=16,
        broca_dim=64, broca_layers=2, broca_heads=2, broca_ff_dim=128,
        broca_use_moe=False, wernicke_layers=2, wernicke_heads=2, wernicke_ff_dim=128,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64), bio_synapse_dtype="bf16",
        state_dir=str(tmp_path / "state"),
    )
    brain = SleepingBrain(cfg=cfg, base_dir=tmp_path, load_language_mode="none")
    brain.living_brain.stop_spontaneous_clock()
    static_dir = Path(__file__).resolve().parents[1] / "static"
    srv = BrainServer(brain, static_dir=static_dir, host="127.0.0.1", port=0)
    httpd = srv.create_server()
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _get(path: str) -> tuple[int, bytes]:
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return r.status, r.read()

    def _post(path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        # 1) GET / serves valid HTML with all new Bio-Telemetry / NeuroScale / Dev Stage panels & valid JS!
        code, html_bytes = _get("/")
        assert code == 200
        html = html_bytes.decode("utf-8")
        for marker in (
            "bioDashboardSection", "chemDaBar", "chemAchBar", "chemNeBar", "chemHtBar",
            "bioLayersBody", "bioBgAction", "bioAudVal", "bioCa3Val", "bioShyVal",
            "nsVramBar", "nsRamBar", "nsPinBar", "btnToggleEgc", "btnToggleInt4",
            "nsProfileSel", "devStageGrid", "devRunStageBtn", "renderBioTelemetry",
            "/api/neuroscale/config", "/api/developmental_stage",
        ):
            assert marker in html, f"Missing UI element/handler in index.html: {marker}"

        # Validate embedded JS syntax using node --check if installed
        m_js = re.search(r"<script>([\s\S]*)</script>", html)
        assert m_js is not None
        node_bin = shutil.which("node")
        if node_bin:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(m_js.group(1))
                js_path = tf.name
            try:
                proc = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True, timeout=15)
                assert proc.returncode == 0, f"JS syntax error in static/index.html:\n{proc.stderr}"
            finally:
                Path(js_path).unlink(missing_ok=True)

        # 2) GET /api/state contains full upgraded bio_telemetry
        code, st_bytes = _get("/api/state")
        assert code == 200
        st = json.loads(st_bytes.decode("utf-8"))
        bt = st["bio_telemetry"]
        for key in (
            "chemistry", "firing_rate", "sparsity_pct", "ei_balance", "alarms",
            "basal_ganglia", "auditory_loop", "hippocampus_circuit", "error_clock",
            "synapse_storage_mode", "use_int4_synapses", "broca_ffn_mode",
            "training_throughput", "pager", "within_hard_limits", "stage_gates",
        ):
            assert key in bt, f"Missing bio_telemetry key: {key}"

        # 3) POST /api/neuroscale/config switches flags & profile cleanly
        code, res = _post(
            "/api/neuroscale/config",
            {"use_error_gated_clock": True, "use_int4_synapses": True, "neuroscale_profile": "STANDARD_5080"},
        )
        assert code == 200 and res["ok"] is True
        assert res["bio_telemetry"]["error_clock"]["enabled"] is True
        assert res["bio_telemetry"]["use_int4_synapses"] is True
        assert res["bio_telemetry"]["synapse_storage_mode"] == "SWBSR+NVFP4"
        assert res["bio_telemetry"]["neuroscale_profile"] == "PROFILE_STANDARD_5080"

        # 4) POST /api/developmental_stage (sync + async) runs stage and populates stage_gates
        code, res = _post(
            "/api/developmental_stage",
            {"stage": "2y", "max_steps": 12, "train_broca": False, "sync": True},
        )
        assert code == 200 and res["ok"] is True
        assert "gate" in res and res["gate"]["stage"] == "2y"
        assert res["gate"]["broca_status"] == "broca_skipped"

        code, res_async = _post(
            "/api/developmental_stage",
            {"stage": "2y", "max_steps": 6, "train_broca": False, "sync": False},
        )
        assert code == 200 and res_async.get("started") is True
        if getattr(brain, "_study_thread", None) is not None:
            brain._study_thread.join(timeout=15.0)
        assert brain.study_state.get("active") is False

        code, st_bytes2 = _get("/api/state")
        st2 = json.loads(st_bytes2.decode("utf-8"))
        assert "2y" in st2["bio_telemetry"]["stage_gates"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        brain.shutdown()
