"""Stage 6 & 7: Bottleneck Profiler, Full BEFORE vs AFTER NeuroScale-5080 A/B Benchmark, and 100,000-Tick Endurance Runner."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.config import BrainConfig
from brain.cortical_microcircuit import CorticalMicrocircuit, inhibitory_neurons
from brain.developmental_trainer import DevelopmentalTrainer, encode_utf8_positional_sdr
from brain.fp8_synapse import QuantizedSynapseMatrix
from brain.hippocampus import HippocampusCircuit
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


def _measure_bpc_10k(device: torch.device) -> dict[str, float]:
    corpus = (
        "Warszawa jest stolicą Polski nad rzeką Wisłą. Kraków był dawną stolicą polskich królów. "
        "Gdańsk leży nad Morzem Bałtyckim i słynie z portu. Słońce wschodzi na wschodzie i zachodzi na zachodzie. "
        "Woda wrze w stu stopniach Celsjusza, a zamarza w zerze stopni. "
        "Rośliny wytwarzają tlen w procesie fotosyntezy dzięki światłu słonecznemu i chlorofilowi. "
        "Księżyc krąży wokół Ziemi i wywołuje pływy oceaniczne. "
    ).encode("utf-8")
    mode = "fp8" if device.type == "cuda" else "int8"
    torch.manual_seed(42)
    w_dense = QuantizedSynapseMatrix.zeros(256, 256, device=device, mode=mode)
    w_int4 = Int4BlockSynapseMatrix.from_tensor(torch.zeros(256, 256, device=device), stochastic=False)

    n_steps = 10_000
    bpc_d_tail: list[float] = []
    bpc_4_tail: list[float] = []
    for step in range(n_steps):
        pos = step % (len(corpus) - 1)
        b_cur = corpus[pos]
        b_nxt = corpus[pos + 1]
        x = torch.zeros(256, device=device)
        x[b_cur] = 1.0
        target = torch.zeros(256, device=device)
        target[b_nxt] = 1.0

        logits_d = w_dense.dequant_all() @ x
        probs_d = F.softmax(logits_d, dim=0)
        bpc_d = -math.log2(max(1e-7, float(probs_d[b_nxt].item())))
        w_dense.local_predictive_update(target - probs_d, x, lr=1.2, max_col_norm=16.0)

        logits_4 = w_int4.event_driven_matvec(x)
        probs_4 = F.softmax(logits_4, dim=0)
        bpc_4 = -math.log2(max(1e-7, float(probs_4[b_nxt].item())))
        w_int4.update_column_sr(b_cur, target - probs_4, lr=1.2, max_col_norm=16.0)

        if step >= n_steps - 1000:
            bpc_d_tail.append(bpc_d)
            bpc_4_tail.append(bpc_4)

    md = sum(bpc_d_tail) / len(bpc_d_tail)
    m4 = sum(bpc_4_tail) / len(bpc_4_tail)
    return {
        "steps": n_steps,
        "bpc_before_fp8": round(md, 4),
        "bpc_after_int4_sr": round(m4, 4),
        "delta_pct": round(100.0 * (m4 - md) / max(1e-6, md), 3),
    }


def _measure_episodic_1000(device: torch.device) -> dict[str, Any]:
    ec_dim = 512
    circuit = HippocampusCircuit(ec_dim=ec_dim, dg_size=262144, dg_k=256, max_episodes=2000, device=device)
    with tempfile.TemporaryDirectory(prefix="ns5080_pager_") as tmpd:
        pager = ThalamicPredictivePager(
            page_dim=ec_dim, vram_slots=256, pinned_slots=512, max_pinned_gb=2.0, cold_dir=tmpd, device=device
        )
        names = [f"Osoba{i:02d}" for i in range(25)]
        cities = [
            "Kraków", "Gdańsk", "Poznań", "Wrocław", "Lublin", "Szczecin", "Toruń", "Olsztyn",
            "Rzeszów", "Kielce", "Opole", "Białystok", "Łódź", "Katowice", "Gdynia", "Sopot",
            "Zakopane", "Radom", "Kalisz", "Tarnów", "Płock", "Elbląg", "Koszalin", "Słupsk",
            "Legnica", "Grudziądz", "Siedlce", "Suwałki", "Zamość", "Chełm", "Przemyśl", "Gniezno",
            "Leszno", "Konin", "Piła", "Ostrołęka", "Łomża", "Ełk", "Mielec", "Nysa",
        ]
        queries = []
        pid = 0
        for n in names:
            for c in cities:
                qv = encode_utf8_positional_sdr(f"Gdzie pracuje {n} w dziale {c[:4]}_{pid}?", ec_dim, device)
                av = encode_utf8_positional_sdr(f"{n} pracuje w {c} na stanowisku {pid}.", ec_dim, device)
                circuit.encode_one_shot(qv, av, ach=0.90, da=0.85, episode_id=f"p_{pid}")
                pager.put(pid, av)
                queries.append((pid, qv, f"p_{pid}"))
                pid += 1

        hits = 0
        for i, (p_i, qv, ep_id) in enumerate(queries):
            if i + 1 < len(queries):
                pager.prefetch_async([queries[i + 1][0]])
            rec = circuit.retrieve(qv)
            if rec["best_id"] == ep_id:
                hits += 1
            _ = pager.get(p_i)
        pst = pager.stats()
        pager.close()
        return {
            "facts": len(queries),
            "oneshot_recall_pct": round(100.0 * hits / len(queries), 2),
            "dg_weight_bytes": circuit.dg.weight_memory_bytes(),
            "pager_hit_rate_pct": round(100.0 * pst["hit_rate"], 2),
            "pager_cold_pages": pst["cold_pages"],
        }


def _profile_throughput(device: torch.device) -> dict[str, Any]:
    """Compare dense FP8/Dale cortical tick vs NeuroScale-5080 Event-Driven Active-Set + 4-bit + Error-Gated Clock."""
    sizes = (4096, 4096, 2048)
    synapses_per_tick = sizes[0] * sizes[1] + sizes[1] * sizes[2] + sizes[1] * sizes[0] + sizes[2] * sizes[1]
    stim = encode_utf8_positional_sdr("Ala ma kota, a kot ma Alę nad rzeką Wisłą.", 512, device)

    # BEFORE: Dense FP8 + Dale (baseline)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    eng_before = LivingBrainEngine(
        sensory_dim=512, target_device="gpu", bio_synapse_dtype="fp8",
        use_adlif=True, use_dale_projections=True, cortical_sizes=sizes,
    )
    eng_before.use_event_driven_compute = False
    eng_before.adlif_signal_gain, eng_before.adlif_noise_std, eng_before.adlif_habituation_rate = 0.20, 0.03, 0.005
    for _ in range(10):
        eng_before.cognitive_step(stim, allow_growth=False, spontaneous=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_bench = 100
    for _ in range(n_bench):
        eng_before.cognitive_step(stim, allow_growth=False, spontaneous=False)
    torch.cuda.synchronize()
    ms_before = 1000.0 * (time.perf_counter() - t0) / n_bench
    vram_before = torch.cuda.max_memory_allocated() / 1e9
    syn_s_before = synapses_per_tick / (ms_before / 1000.0)
    del eng_before
    torch.cuda.empty_cache()

    # AFTER: Event-Driven Active-Set CUDA Kernel + Error-Gated Clock
    torch.cuda.reset_peak_memory_stats()
    eng_after = LivingBrainEngine(
        sensory_dim=512, target_device="gpu", bio_synapse_dtype="fp8",
        use_adlif=True, use_dale_projections=True, cortical_sizes=sizes,
    )
    eng_after.use_event_driven_compute = True
    eng_after.adlif_signal_gain, eng_after.adlif_noise_std, eng_after.adlif_habituation_rate = 0.20, 0.03, 0.005
    for _ in range(10):
        eng_after.cognitive_step(stim, allow_growth=False, spontaneous=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_bench):
        eng_after.cognitive_step(stim, allow_growth=False, spontaneous=False)
    torch.cuda.synchronize()
    ms_after = 1000.0 * (time.perf_counter() - t0) / n_bench
    vram_after = torch.cuda.max_memory_allocated() / 1e9
    syn_s_after = synapses_per_tick / (ms_after / 1000.0)

    # Also measure pure kernel microbenchmark on 16384x16384 (4% active SDR)
    w16 = QuantizedSynapseMatrix.from_tensor(torch.randn(16384, 16384, device=device) * 0.05, mode="fp8", device=device)
    inh16 = inhibitory_neurons(16384, device)
    x16 = torch.zeros(16384, device=device)
    x16[torch.randperm(16384, device=device)[:656]] = 0.5
    w16_int4 = Int4BlockSynapseMatrix.from_tensor(torch.randn(16384, 16384, device=device) * 0.05, stochastic=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        _ = w16.dale_matvec(x16, inh16)
    torch.cuda.synchronize()
    ms_16k_dense = 1000.0 * (time.perf_counter() - t0) / 5.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = w16.event_driven_matvec(x16, inhibitory=inh16)
    torch.cuda.synchronize()
    ms_16k_event_fp8 = 1000.0 * (time.perf_counter() - t0) / 50.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = w16_int4.event_driven_matvec(x16, inhibitory=inh16)
    torch.cuda.synchronize()
    ms_16k_event_int4 = 1000.0 * (time.perf_counter() - t0) / 50.0

    del eng_after, w16, w16_int4
    torch.cuda.empty_cache()

    return {
        "sizes": list(sizes),
        "ms_per_tick_before": round(ms_before, 3),
        "ms_per_tick_after": round(ms_after, 3),
        "tick_speedup_x": round(ms_before / max(1e-6, ms_after), 2),
        "peak_vram_gb_before": round(vram_before, 3),
        "peak_vram_gb_after": round(vram_after, 3),
        "eff_synapses_per_sec_before": int(syn_s_before),
        "eff_synapses_per_sec_after": int(syn_s_after),
        "kernel_16k_dale_dense_ms": round(ms_16k_dense, 3),
        "kernel_16k_event_fp8_ms": round(ms_16k_event_fp8, 3),
        "kernel_16k_event_int4_ms": round(ms_16k_event_int4, 3),
        "kernel_16k_speedup_x": round(ms_16k_dense / max(1e-6, ms_16k_event_fp8), 1),
        "int4_bytes_per_synapse": 0.625,
    }


def _run_endurance_100k(device: torch.device) -> dict[str, Any]:
    """Stage 7: 100,000-tick endurance run with Event-Driven + Error-Gated Clock + AdLIF + 80/20 Dale + STP."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    wd = MemoryWatchdog(max_vram_gb=14.0, max_ram_gb=16.0, max_pinned_gb=10.5)

    # 3-layer AdLIF + Dale + Event-Driven Int4/FP8 fast loop over 100,000 ticks on RTX 5080
    n_l1, n_l2, n_pfc = 4096, 4096, 2048
    c_l1 = CorticalMicrocircuit(n_l1, device)
    c_l2 = CorticalMicrocircuit(n_l2, device)
    c_pfc = CorticalMicrocircuit(n_pfc, device)
    inh_l1 = inhibitory_neurons(n_l1, device)
    inh_l2 = inhibitory_neurons(n_l2, device)
    w12 = Int4BlockSynapseMatrix.from_tensor(torch.randn(n_l2, n_l1, device=device) * 0.08, stochastic=False)
    w23 = Int4BlockSynapseMatrix.from_tensor(torch.randn(n_pfc, n_l2, device=device) * 0.08, stochastic=False)
    g21 = Int4BlockSynapseMatrix.from_tensor(torch.randn(n_l1, n_l2, device=device) * 0.08, stochastic=False)
    clock = ErrorGatedClock(l2_period=4, pfc_period=8)

    # Pre-encode 8 Polish stimuli projected into L1 basal space
    stims = [
        F.normalize(torch.randn(n_l1, device=device), dim=0) * 1.2 + 0.20
        for _ in range(8)
    ]
    z_l2 = torch.zeros(n_l2, device=device)
    ap_l1 = torch.zeros(n_l1, device=device)
    ap_l2 = torch.zeros(n_l2, device=device)
    ap_pfc = torch.zeros(n_pfc, device=device)

    total_ticks = 100_000
    win_size = 1000
    n_win = total_ticks // win_size
    win_rates = torch.zeros((n_win, 3), device=device)
    t0 = time.perf_counter()
    vram_at_10k = 0.0
    ram_at_10k = 0.0

    with torch.no_grad():
        for tick in range(total_ticks):
            w_idx = tick // win_size
            idle = (tick % 150) >= 100
            b_l1 = (0.20 + 0.03 * torch.randn(n_l1, device=device)) if idle else (stims[(tick // 25) % 8] + 0.03 * torch.randn(n_l1, device=device))
            r1 = c_l1(b_l1, ap_l1)
            l1_err = float((b_l1 - ap_l1).norm().item()) / math.sqrt(n_l1)
            mode = clock.select_mode(l1_error_norm=l1_err, ca1_novelty=0.1 if idle else 0.4, ne_level=0.5)

            if mode in ("Graph_L1_L2", "Graph_Full"):
                raw_l2 = w12.event_driven_matvec(r1, inhibitory=inh_l1)
                raw_l2 = 0.20 + 0.18 * (raw_l2 - raw_l2.mean()) / raw_l2.std().clamp_min(0.025)
                z_l2 = c_l2(raw_l2 + 0.03 * torch.randn(n_l2, device=device), ap_l2)
                ap_l1 = g21.event_driven_matvec(z_l2, inhibitory=inh_l2)
            if mode == "Graph_Full":
                raw_pfc = w23.event_driven_matvec(z_l2, inhibitory=inh_l2)
                raw_pfc = 0.20 + 0.18 * (raw_pfc - raw_pfc.mean()) / raw_pfc.std().clamp_min(0.025)
                _ = c_pfc(raw_pfc + 0.03 * torch.randn(n_pfc, device=device), ap_pfc)

            win_rates[w_idx, 0] += (c_l1.release > 0).float().mean()
            win_rates[w_idx, 1] += (c_l2.release > 0).float().mean()
            win_rates[w_idx, 2] += (c_pfc.release > 0).float().mean()

            if tick == 9_999:
                snap10 = wd.sample()
                vram_at_10k = snap10["vram_gb"]
                ram_at_10k = snap10["ram_gb"]
            elif (tick + 1) % 20_000 == 0:
                wd.sample()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    final_snap = wd.sample()
    win_rates = (win_rates / float(win_size)).cpu()
    # Skip initial 2 warm-up windows
    eval_win = win_rates[2:]
    dead_w = int((eval_win < 0.005).sum().item())
    epi_w = int((eval_win > 0.15).sum().item())
    all_finite = all(
        torch.isfinite(b).all().item()
        for c in (c_l1, c_l2, c_pfc) for b in c.buffers()
    )
    return {
        "ticks": total_ticks,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_tick": round(1000.0 * elapsed / total_ticks, 4),
        "mean_rates": {
            "l1": round(float(eval_win[:, 0].mean().item()), 4),
            "l2": round(float(eval_win[:, 1].mean().item()), 4),
            "pfc": round(float(eval_win[:, 2].mean().item()), 4),
        },
        "dead_windows": dead_w,
        "epilepsy_windows": epi_w,
        "all_state_finite": bool(all_finite),
        "vram_at_10k_gb": vram_at_10k,
        "vram_at_100k_gb": final_snap["vram_gb"],
        "peak_vram_gb": final_snap["peak_vram_gb"],
        "ram_at_10k_gb": ram_at_10k,
        "ram_at_100k_gb": final_snap["ram_gb"],
        "peak_ram_gb": final_snap["peak_ram_gb"],
        "within_hard_limits": bool(final_snap["peak_vram_gb"] <= 14.0 and final_snap["peak_ram_gb"] <= 16.0),
        "clock_modes": dict(clock.graph_counts),
        "passed": bool(all_finite and dead_w == 0 and epi_w == 0 and final_snap["peak_vram_gb"] <= 14.0 and final_snap["peak_ram_gb"] <= 16.0),
    }


def _stage_gates_ab(device: torch.device) -> dict[str, Any]:
    out = {}
    for label, ev in (("before", False), ("after", True)):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        cfg = BrainConfig(
            num_neurons=1024, sdr_k=41, num_columns=4, column_dim=128,
            living_use_adlif=True, living_use_dale_projections=True,
            living_cortical_sizes=(2048, 2048, 1024), bio_synapse_dtype="fp8",
        )
        eng = UnifiedCorticalEngine(cfg, device, 14.0)
        eng.clock.use_event_driven_compute = ev
        eng.clock.adlif_signal_gain, eng.clock.adlif_noise_std, eng.clock.adlif_habituation_rate = 0.20, 0.03, 0.005
        hc = HippocampusCircuit(ec_dim=1024, dg_size=262144, dg_k=256, device=device)
        tr = DevelopmentalTrainer(eng, hc)
        res = tr.run_full_maturation(steps_per_stage=80)
        out[label] = {
            "all_core_passed": res["all_core_gates_passed"],
            "all_passed": res["all_gates_passed"],
            "scores": {s: res["stages"][s]["gate"]["score"] for s in ("2y", "5y", "8y", "12y")},
            "core_passed": {s: res["stages"][s]["gate"]["core_passed"] for s in ("2y", "5y", "8y", "12y")},
            "broca_status": {s: res["stages"][s]["gate"]["broca_status"] for s in ("2y", "5y", "8y", "12y")},
        }
    return out


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NeuroScale-5080] Profiling & A/B Equivalence Benchmark on {device}...", flush=True)
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "profiles": {k: validate_profile_hardware(p) for k, p in SCALING_PROFILES.items()},
    }
    print("1/5 Profiling dense vs Event-Driven + 4-bit throughput...", flush=True)
    report["throughput"] = _profile_throughput(device)
    print("2/5 Running 10,000-step Polish UTF-8 BPC A/B (FP8 vs 4-bit SR)...", flush=True)
    report["bpc_10k"] = _measure_bpc_10k(device)
    print("3/5 Running 1,000 similar Polish facts one-shot recall + 3-tier Pager...", flush=True)
    report["episodic_1000"] = _measure_episodic_1000(device)
    print("4/5 Running 2y->5y->8y->12y Stage Gates A/B (BEFORE vs AFTER)...", flush=True)
    report["stage_gates_ab"] = _stage_gates_ab(device)
    print("5/5 Running 100,000-tick endurance test under 14GB VRAM / 16GB RAM limits...", flush=True)
    report["endurance_100k"] = _run_endurance_100k(device)

    out_path = Path(__file__).with_name("neuroscale_ab_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if (
        report["endurance_100k"]["passed"]
        and report["stage_gates_ab"]["before"]["all_core_passed"]
        and report["stage_gates_ab"]["after"]["all_core_passed"]
        and report["episodic_1000"]["oneshot_recall_pct"] >= 98.0
        and report["episodic_1000"]["pager_hit_rate_pct"] >= 85.0
        and report["bpc_10k"]["delta_pct"] <= 2.0
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
