"""Reproducible BEFORE vs AFTER Performance, Memory Density & Bio-Quality Benchmark."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.config import BrainConfig
from brain.developmental_trainer import (
    DevelopmentalTrainer,
    _AGE5_EVAL_ONESHOT_FACTS,
    _AGE5_EVAL_OOD_NEGATIVES,
    _AGE8_EVAL_REVERSED_ROLES,
    encode_utf8_positional_sdr,
)
from brain.hippocampus import Hippocampus, HippocampusCircuit
from brain.language_cortex import LanguageCortex
from brain.living_brain import LivingBrainEngine
from brain.neural_cortex import BiologicalAssociativeCortex
from brain.unified_cortical_engine import UnifiedCorticalEngine


def _peak_mem_gb() -> tuple[float, float]:
    vram = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    ram = psutil.Process().memory_info().rss / 1e9
    return round(vram, 4), round(ram, 4)


def _bench_hippocampus(device: torch.device) -> dict[str, Any]:
    """Benchmark record_engrams_batch(500) latency, HippocampusCircuit memory, and CA3 recall."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    num_neurons = 16384
    sdr_k = 656
    hippo = Hippocampus(
        num_neurons=num_neurons,
        sdr_k=sdr_k,
        max_short_term_memories=5000,
        max_semantic_memories=5000,
        device=device,
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
    )

    torch.manual_seed(123)
    n_batch = 500
    sdrs = torch.zeros((n_batch, num_neurons), device=device, dtype=torch.float32)
    idx = torch.randint(0, num_neurons, (n_batch, sdr_k), device=device)
    sdrs.scatter_(1, idx, 1.0 / math.sqrt(sdr_k))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    hippo.record_engrams_batch(
        sdrs,
        importances=[4] * n_batch,
        preview_labels=[f"fact_{i}" for i in range(n_batch)],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_ms = (time.perf_counter() - t0) * 1000.0

    # Measure HippocampusCircuit tensor memory directly (handles both dense & sparse representations)
    circ = hippo.circuit
    circ_bytes = 0
    for attr in (
        "dg_indices", "dg_values", "ec_keys", "payloads",
        "ec_indices", "ec_values", "pay_indices", "pay_values",
        "da_priority", "strengths", "pinned",
    ):
        t = getattr(circ, attr, None)
        if isinstance(t, torch.Tensor):
            circ_bytes += int(t.numel() * t.element_size())
    circ_mb_500 = circ_bytes / (1024.0 * 1024.0)
    # Per-episode bytes (actual stored active rows / capacity)
    m_stored = max(1, len(circ))
    # Estimate at 50k episodes based on bytes per episode
    bytes_per_ep = 0
    for attr in ("dg_indices", "dg_values", "ec_keys", "payloads", "ec_indices", "ec_values", "pay_indices", "pay_values"):
        t = getattr(circ, attr, None)
        if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[0] > 0:
            bytes_per_ep += int(t.shape[1] * t.element_size())
    bytes_per_ep += 9  # da_priority(4) + strengths(4) + pinned(1)
    est_50k_mb = (bytes_per_ep * 50_000) / (1024.0 * 1024.0)

    # Verify recall accuracy on 50 sampled episodes
    hits = 0
    cos_sum = 0.0
    for i in range(0, n_batch, 10):
        rec = circ.retrieve(sdrs[i])
        if rec["recalled_payload"] is not None:
            c = float(F.cosine_similarity(rec["recalled_payload"].unsqueeze(0), sdrs[i].unsqueeze(0)).item())
            cos_sum += c
            if c >= 0.85:
                hits += 1
    recall_pct = 100.0 * hits / 50.0
    mean_cos = cos_sum / 50.0

    del hippo, sdrs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "batch_500_ms": round(batch_ms, 2),
        "circuit_500_mb": round(circ_mb_500, 3),
        "circuit_est_50k_mb": round(est_50k_mb, 2),
        "bytes_per_episode": bytes_per_ep,
        "recall_50_pct": round(recall_pct, 2),
        "mean_recall_cos": round(mean_cos, 4),
    }


def _bench_utf8_encoder(device: torch.device) -> dict[str, Any]:
    sample_texts = [
        f"Warszawa jest stolicą Polski nad Wisłą, a zdanie numer {i} sprawdza szybkość kodowania UTF-8 z polskimi znakami ąćęłńóśźż."
        for i in range(500)
    ]
    t0 = time.perf_counter()
    for txt in sample_texts:
        _ = encode_utf8_positional_sdr(txt, 1024, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return {"encode_500_texts_ms": round(ms, 2)}


def _bench_cortex_ticks(device: torch.device) -> dict[str, Any]:
    """Benchmark LivingBrainEngine ms/tick in standard, ErrorGatedClock, and Int4/SWBSR modes."""
    sizes = (4096, 4096, 2048)
    stim = encode_utf8_positional_sdr("Ala ma kota, a kot ma Alę nad rzeką Wisłą.", 512, device)
    mode = "fp8" if device.type == "cuda" else "bf16"
    results: dict[str, Any] = {}

    for label, egc, int4 in (
        ("standard_fp8", False, False),
        ("error_gated_fp8", True, False),
        ("error_gated_int4", True, True),
    ):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        eng = LivingBrainEngine(
            sensory_dim=512,
            target_device="gpu" if device.type == "cuda" else "ram",
            bio_synapse_dtype=mode,
            use_adlif=True,
            use_dale_projections=True,
            cortical_sizes=sizes,
            use_error_gated_clock=egc,
            use_int4_synapses=int4,
        )
        eng.adlif_signal_gain = 0.20
        eng.adlif_noise_std = 0.03
        eng.adlif_habituation_rate = 0.005

        for _ in range(15):
            eng.cognitive_step(stim, allow_growth=False, spontaneous=False, ca1_novelty=0.10)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_ticks = 120
        for i in range(n_ticks):
            eng.cognitive_step(stim, allow_growth=False, spontaneous=False, ca1_novelty=0.10)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_tick = elapsed_ms / n_ticks
        living_mb = eng.living_memory_mb()
        vram_gb, ram_gb = _peak_mem_gb()
        rates = {
            lname: round(float(eng._microcircuits[lname].rate.mean().item()) * 100.0, 2)
            for lname in ("l1", "l2", "pfc")
        }
        ei = {
            lname: round(float((~eng._inhibitory[lname]).float().mean().item()), 3)
            for lname in ("l1", "l2", "pfc")
        }
        results[label] = {
            "ms_per_tick": round(ms_tick, 3),
            "living_mb": round(living_mb, 2),
            "peak_vram_gb": vram_gb,
            "peak_ram_gb": ram_gb,
            "sparsity_pct": rates,
            "exc_fraction": ei,
            "clock_counts": dict(eng.error_clock.graph_counts),
        }
        del eng
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def _bench_broca_training(device: torch.device) -> dict[str, Any]:
    """Benchmark Broca training samples/s, bytes/s, and loss after fixed steps."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(42)
    cfg = BrainConfig(
        num_neurons=1024,
        sdr_k=41,
        num_columns=8,
        column_dim=256,
        wernicke_layers=4,
        wernicke_heads=4,
        wernicke_ff_dim=512,
        broca_dim=256,
        broca_layers=4,
        broca_heads=4,
        broca_ff_dim=512,
        broca_use_moe=True,
        broca_num_experts=4,
        broca_moe_top_k=2,
        broca_moe_expert_dim=256,
        broca_batch_size=16,
        broca_gradient_checkpointing=True,
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
    )
    cortex = BiologicalAssociativeCortex(cfg, device)
    lc = LanguageCortex(cfg, device)
    lc.load_sync()

    # Mix of short and medium Polish sentences (realistic Parquet / dialogue length distribution)
    base_texts = [
        "Warszawa jest stolicą Polski.",
        "Kot pije mleko.",
        "Słońce świeci na niebie i ogrzewa ziemię wiosną.",
        "Kraków był dawną stolicą królów Polski nad rzeką Wisłą.",
        "Fotosynteza pozwala roślinom wytwarzać tlen dzięki światłu słonecznemu.",
        "Gdańsk leży nad Morzem Bałtyckim.",
        "Zima przynosi mróz i biały śnieg na szczyty gór.",
        "Pies biegnie wesoło po zielonej łące za piłką.",
        "Księżyc krąży wokół Ziemi i wywołuje pływy morskie w oceanach.",
        "Woda zamarza w temperaturze zera stopni Celsjusza i wrze w stu stopniach.",
        "Dzień dobry!",
        "Czy wiesz, jak daleko znajduje się najbliższa gwiazda od Układu Słonecznego?",
        "Mały chłopiec buduje zamek z piasku na słonecznej plaży.",
        "Pociąg ekspresowy mknie szybko przez most nad szeroką rzeką.",
        "Dobra książka rozwija wyobraźnię i poszerza słownictwo każdego dnia.",
        "W lesie rosną wysokie sosny, stare dęby oraz pachnące grzyby.",
    ]
    texts = base_texts * 6  # 96 examples = 6 batches * 3 epochs = 18 steps
    total_bytes = sum(len(t.encode("utf-8")) for t in texts) * 3
    total_samples = len(texts) * 3

    # Warmup 1 epoch
    lc.train_denoising_sleep(texts[:16], epochs=1, cortex=cortex)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = lc.train_denoising_sleep(texts, epochs=3, cortex=cortex)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)
    vram_gb, ram_gb = _peak_mem_gb()

    del lc, cortex
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "samples": total_samples,
        "elapsed_sec": round(elapsed, 3),
        "samples_per_sec": round(total_samples / elapsed, 2),
        "bytes_per_sec": round(total_bytes / elapsed, 1),
        "loss_start": res.get("loss_start"),
        "loss_end": res.get("loss_end"),
        "steps": res.get("steps"),
        "peak_vram_gb": vram_gb,
        "peak_ram_gb": ram_gb,
    }


def _bench_bio_quality(device: torch.device) -> dict[str, Any]:
    """Measure DG separation, CA3 one-shot recall, D2 No-Go honesty, and stage gates."""
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    cfg = BrainConfig(
        num_neurons=1024, sdr_k=41, num_columns=4, column_dim=128,
        living_use_adlif=True, living_use_dale_projections=True,
        living_cortical_sizes=(2048, 2048, 1024),
        bio_synapse_dtype="fp8" if device.type == "cuda" else "bf16",
    )
    eng = UnifiedCorticalEngine(cfg, device, 14.0)
    eng.clock.adlif_signal_gain = 0.20
    eng.clock.adlif_noise_std = 0.03
    eng.clock.adlif_habituation_rate = 0.005
    hc = HippocampusCircuit(ec_dim=1024, dg_size=262144, dg_k=256, device=device)
    tr = DevelopmentalTrainer(eng, hc)
    res = tr.run_full_maturation(steps_per_stage=60)

    # DG separation on reversed roles
    dg_seps = []
    for a, b in _AGE8_EVAL_REVERSED_ROLES:
        va = encode_utf8_positional_sdr(a, 1024, device)
        vb = encode_utf8_positional_sdr(b, 1024, device)
        ia, da = hc.dg.expand(va)
        ib, db = hc.dg.expand(vb)
        sa, oa = torch.sort(ia)
        sv = da.index_select(0, oa)
        pos = torch.searchsorted(sa, ib)
        pc = pos.clamp(max=sa.numel() - 1)
        ov = float((torch.where((pos < sa.numel()) & (sa[pc] == ib), sv[pc], torch.zeros_like(db)) * db).sum().item())
        dg_seps.append(1.0 - ov)

    vram_gb, ram_gb = _peak_mem_gb()
    return {
        "all_core_gates_passed": res["all_core_gates_passed"],
        "stage_scores": {s: res["stages"][s]["gate"]["score"] for s in ("2y", "5y", "8y", "12y")},
        "oneshot_recall_pct": res["stages"]["5y"]["gate"]["metrics"]["oneshot_recall_pct"],
        "d2_nogo_pct": res["stages"]["5y"]["gate"]["metrics"]["honest_d2_silence_pct"],
        "dg_mean_separation": round(sum(dg_seps) / len(dg_seps), 4),
        "peak_vram_gb": vram_gb,
        "peak_ram_gb": ram_gb,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("before", "after"), required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {
        "phase": args.phase,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    print(f"[{args.phase.upper()}] 1/5 Hippocampus batch(500) + memory...", flush=True)
    report["hippocampus"] = _bench_hippocampus(device)
    print(f"[{args.phase.upper()}] 2/5 UTF-8 encoder...", flush=True)
    report["utf8_encoder"] = _bench_utf8_encoder(device)
    print(f"[{args.phase.upper()}] 3/5 Cortex ticks (4096/4096/2048)...", flush=True)
    report["cortex"] = _bench_cortex_ticks(device)
    print(f"[{args.phase.upper()}] 4/5 Broca training...", flush=True)
    report["broca_train"] = _bench_broca_training(device)
    print(f"[{args.phase.upper()}] 5/5 Bio quality gates...", flush=True)
    report["bio_quality"] = _bench_bio_quality(device)

    out_path = Path(__file__).with_name(f"perf_baseline_{args.phase}.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
