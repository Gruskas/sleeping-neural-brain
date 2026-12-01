from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn

from brain.agent import SleepingBrain, UNIFIED_TRAINING_PRESETS
from brain.config import BrainConfig
from brain.developmental_trainer import (
    EVAL_30_DIALOGUE_TURNS,
    EVAL_30_OOD_TESTS,
    EVAL_30_REASONING_TESTS,
    EVAL_30_TASK_TESTS,
    EWCAnchor,
    _TRAIN_FALLBACK_TEXTS,
)
from brain.language_cortex import parse_thought_and_answer
from brain.teacher_distill import (
    BUILT_IN_IGNORANCE_PAIRS,
    BUILT_IN_MULTITURN_CONVERSATIONS,
    BUILT_IN_TASK_EXECUTION_PAIRS,
    BUILT_IN_THOUGHT_REASONING_PAIRS,
)
from server import BrainServer


def _tiny_cfg(tmp_path: Path) -> BrainConfig:
    return BrainConfig(
        language_bootstrap_epochs=0,
        num_neurons=64,
        sdr_k=4,
        num_columns=4,
        column_dim=16,
        wernicke_layers=2,
        wernicke_heads=2,
        wernicke_ff_dim=64,
        broca_dim=64,
        broca_layers=2,
        broca_heads=2,
        broca_ff_dim=128,
        broca_use_moe=False,
        broca_ffn_mode="dense",
        broca_batch_size=4,
        broca_micro_batch_size=2,
        broca_grad_accum_steps=2,
        broca_max_seq_len=160,
        broca_max_new_bytes=64,
        broca_use_cuda_graphs=False,
        rem_batch_size=2,
        rem_2hop_steps=1,
        self_critique_candidates=1,
        living_use_adlif=True,
        living_use_dale_projections=True,
        living_cortical_sizes=(128, 96, 64),
        bio_synapse_dtype="bf16",
        state_dir=str(tmp_path / "state"),
    )


def test_vram_breakdown_and_hopfield_cache_and_adlif_cleanup(tmp_path: Path) -> None:
    expected_alloc_conf = "max_split_size_mb" if sys.platform == "win32" else "expandable_segments"
    assert expected_alloc_conf in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")

    cfg_peer = BrainConfig.from_vram_preset("low_vram_peer")
    assert cfg_peer.broca_ffn_mode == "peer"
    cfg_cmoe = BrainConfig.from_vram_preset("compact_moe")
    assert cfg_cmoe.broca_num_experts == 4

    brain = SleepingBrain(cfg=_tiny_cfg(tmp_path), base_dir=tmp_path, load_language_mode="sync")
    brain.living_brain.stop_spontaneous_clock()
    try:
        # AdLIF mode must not allocate legacy E_assoc_rec
        assert brain.living_brain.E_assoc_rec is None

        # vram_breakdown exposes all required keys in method and snapshot()
        vb = brain.vram_breakdown()
        snap_vb = brain.snapshot()["bio_telemetry"]["vram_breakdown"]
        for k in (
            "wernicke_mb", "broca_mb", "cortex_living_mb", "hippocampus_mb",
            "other_mb", "allocated_mb", "reserved_mb", "cuda_overhead_mb",
        ):
            assert k in vb and k in snap_vb
        expected_other = max(
            0.0,
            vb["allocated_mb"] - (vb["wernicke_mb"] + vb["broca_mb"] + vb["cortex_living_mb"] + vb["hippocampus_mb"]),
        )
        assert abs(vb["other_mb"] - expected_other) <= 0.15

        # Hopfield bank caching avoids reallocating on repeated calls
        b1 = brain.hippocampus.get_hopfield_bank()
        b2 = brain.hippocampus.get_hopfield_bank()
        assert b1 is b2
    finally:
        brain.shutdown()


def test_eval30_strictly_disjoint_from_training() -> None:
    train_texts: set[str] = set()
    for arr in _TRAIN_FALLBACK_TEXTS.values():
        train_texts.update(t.strip().lower() for t in arr)
    for q, a in BUILT_IN_IGNORANCE_PAIRS + BUILT_IN_THOUGHT_REASONING_PAIRS:
        train_texts.add(q.strip().lower())
        train_texts.add(a.strip().lower())
    for conv in BUILT_IN_MULTITURN_CONVERSATIONS:
        for u, a in conv:
            train_texts.add(u.strip().lower())
            train_texts.add(a.strip().lower())
    for item in BUILT_IN_TASK_EXECUTION_PAIRS:
        train_texts.add(item["q"].strip().lower())
        train_texts.add(item["a"].strip().lower())

    eval_prompts: list[str] = []
    eval_prompts.extend(p for _, p in EVAL_30_DIALOGUE_TURNS)
    eval_prompts.extend(str(it["prompt"]) for it in EVAL_30_REASONING_TESTS)
    eval_prompts.extend(str(it["prompt"]) for it in EVAL_30_TASK_TESTS)
    eval_prompts.extend(p for _, p in EVAL_30_OOD_TESTS)
    assert len(eval_prompts) == 30
    for ep in eval_prompts:
        assert ep.strip().lower() not in train_texts, f"Eval leakage detected: {ep}"


def test_unified_training_4_phases_and_eval30_and_endpoints(tmp_path: Path) -> None:
    brain = SleepingBrain(cfg=_tiny_cfg(tmp_path), base_dir=tmp_path, load_language_mode="sync")
    brain.living_brain.stop_spontaneous_clock()
    try:
        # Test parse_thought_and_answer
        th, ans = parse_thought_and_answer("[MYŚL] Krok 1: A -> B. [ODP] Odpowiedź B.")
        assert "Krok 1" in th and ans == "Odpowiedź B."

        # Run compact 4-phase unified training end-to-end
        res = brain.run_unified_training(
            mode="full",
            parquet_steps=4,
            dialogue_epochs=2,
            use_bielik=False,
            run_sleep_after_phase=True,
            run_eval_after=False,
            max_phase_pairs=32,
        )
        assert res["ok"] is True
        for st in ("2y", "5y", "8y", "12y"):
            assert st in res["stages"]
            assert res["stages"][st]["broca"].get("trained") is True
        assert brain.living_brain.total_synapses_pruned >= 0

        # Test HTTP endpoints /api/unified_training and /api/eval_30
        static_dir = Path(__file__).resolve().parents[1] / "static"
        srv = BrainServer(brain, static_dir=static_dir, host="127.0.0.1", port=0)
        httpd = srv.create_server()
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # Verify /api/eval_30 returns all 30 tasks
            req = urllib.request.Request(
                f"{base}/api/eval_30",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                ev = json.loads(r.read().decode("utf-8"))
            assert ev["ok"] is True
            assert ev["total_tasks"] == 30
            assert set(ev["by_group"].keys()) == {"dialogue", "reasoning", "tasks", "ood"}
            # Math AST tasks t4 & t5 must pass deterministically
            assert ev["by_group"]["tasks"]["passed"] >= 2

            # Verify removed orphan routes return 404
            for orphan in ("/api/train_teacher", "/api/study/turbo", "/api/curriculum"):
                req_o = urllib.request.Request(
                    f"{base}{orphan}",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req_o, timeout=5)
                    raise AssertionError(f"Orphan endpoint should be 404: {orphan}")
                except urllib.error.HTTPError as he:
                    assert he.code == 404
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        brain.shutdown()


def test_ewc_cpu_bf16_offload_and_streaming_penalty() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = nn.Sequential(nn.Linear(64, 128), nn.Linear(128, 32)).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
    loss0 = mod(x).float().pow(2).mean()
    loss0.backward()

    ewc = EWCAnchor(ewc_lambda=0.2)
    saved = ewc.consolidate(mod)
    assert saved == 4
    # Anchor & Fisher MUST live on CPU in bfloat16 (0 bytes GPU idle) and grads cleared
    for name, p in mod.named_parameters():
        assert p.grad is None
        assert ewc._params_star[name].device.type == "cpu"
        assert ewc._params_star[name].dtype == torch.bfloat16
        assert ewc._fisher_diag[name].device.type == "cpu"
        assert ewc._fisher_diag[name].dtype == torch.bfloat16

    # Perturb weights and verify streaming penalty + exact analytical gradient
    with torch.no_grad():
        for p in mod.parameters():
            p.add_(0.1 * torch.randn_like(p))
    pen = ewc.penalty(mod)
    assert pen.device.type == device.type
    assert float(pen.item()) > 0.0
    pen.backward()

    # Compare streaming grad vs naive FP32 EWC grad on CPU reference
    for name, p in mod.named_parameters():
        assert p.grad is not None
        star = ewc._params_star[name].to(device=device, dtype=torch.float32)
        fish = ewc._fisher_diag[name].to(device=device, dtype=torch.float32)
        expected_g = (0.2 / float(p.numel())) * fish * (p.detach().float() - star)
        assert torch.allclose(p.grad.float(), expected_g, atol=1e-2, rtol=5e-2)

    ewc.clear()
    assert len(ewc._params_star) == 0 and len(ewc._fisher_diag) == 0


def test_async_phase1_and_sleep_release_op_locks(tmp_path: Path) -> None:
    brain = SleepingBrain(cfg=_tiny_cfg(tmp_path), base_dir=tmp_path, load_language_mode="sync")
    brain.living_brain.stop_spontaneous_clock()
    try:
        # 1) Launch async Phase 1 (exactly what GUI "Faza 1 -> Start programu" calls)
        res = brain.start_unified_training_async({
            "mode": "1",
            "parquet_steps": 4,
            "dialogue_epochs": 2,
            "use_bielik": False,
            "run_sleep_after_phase": True,
        })
        assert res["started"] is True
        assert brain._study_thread is not None
        brain._study_thread.join(timeout=60)
        assert not brain._study_thread.is_alive()

        # Verify ALL locks & UI states are cleanly released after Phase 1
        snap = brain.snapshot()
        assert brain._active_op is None
        assert snap["active_op"] is None
        assert snap["state_mode"] == "AWAKE"
        assert snap["study"]["active"] is False
        assert snap["unified_training"]["active"] is False

        # 2) Subsequent Sleep MUST succeed immediately (was permanently locked before fix!)
        rep = brain.sleep_now(visual_pacing=False)
        assert rep.night_number >= 1
        assert brain._active_op is None
        assert brain.state_mode == "AWAKE"

        # 3) Subsequent async developmental stage MUST also succeed and release lock
        res_dev = brain.start_developmental_stage_async("2y", max_steps=8, train_broca=True, broca_epochs=1)
        assert res_dev["started"] is True
        assert brain._study_thread is not None
        brain._study_thread.join(timeout=60)
        assert not brain._study_thread.is_alive()
        assert brain._active_op is None
        assert brain.state_mode == "AWAKE"
        assert brain.study_state["active"] is False
    finally:
        brain.shutdown()


def test_unified_training_presets_and_gui_dark_inputs() -> None:
    assert set(UNIFIED_TRAINING_PRESETS.keys()) == {"fast", "standard", "overnight"}
    std = UNIFIED_TRAINING_PRESETS["standard"]
    ovn = UNIFIED_TRAINING_PRESETS["overnight"]
    fst = UNIFIED_TRAINING_PRESETS["fast"]
    assert std["parquet_steps"] == 4000
    assert std["phase1_target_loss"] <= 1.15
    assert std["dialogue_target_loss"] <= 0.65
    assert 80 <= std["dialogue_epochs"] <= 120
    assert std["use_bielik"] is True
    assert ovn["use_bielik"] is True
    assert 80 <= ovn["dialogue_epochs"] <= 120
    assert fst["use_bielik"] is False

    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert 'input[type="number"]' in html
    for marker in (
        'id="utPreset-fast"',
        'id="utPreset-standard"',
        'id="utPreset-overnight"',
        'id="utParquetStepsLbl"',
        'id="utDialogueEpochsLbl"',
        'id="utUseBielik" type="checkbox" checked',
    ):
        assert marker in html, f"Missing GUI marker: {marker}"


def test_cuda_adamw_sr_kernel_no_stagnation() -> None:
    from brain.memory_optimizer import BlockwiseAdamW8bit, get_adamw_sr_cuda_ext

    if not torch.cuda.is_available():
        return
    ext = get_adamw_sr_cuda_ext()
    assert ext is not None
    # Verify both large blockwise-8bit (>=2048) and small fp32-state (<2048) BF16 params update without stagnation
    p_big = torch.ones(16384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p_small = torch.ones(256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    opt = BlockwiseAdamW8bit([p_big, p_small], lr=1e-4, weight_decay=0.0)
    for _ in range(50):
        p_big.grad = torch.full_like(p_big, 0.1)
        p_small.grad = torch.full_like(p_small, 0.1)
        opt.step()
    torch.cuda.synchronize()
    # Exact expected value is 1.0 - 50 * 1e-4 = 0.9950 (naive BF16 without SR stays stuck at 1.0000!)
    assert abs(float(p_big.float().mean().item()) - 0.995) < 5e-4
    assert abs(float(p_small.float().mean().item()) - 0.995) < 1.5e-3
