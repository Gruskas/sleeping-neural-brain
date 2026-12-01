"""Stage 1 stability run: AdLIF + Dale cortex on GPU over N ticks of Polish UTF-8 / idle input.

Usage: python scripts/stage1_stability.py [--ticks 10000] [--sizes 16384 16384 8192] [--cpu]
Writes a JSON report next to the script (stage1_stability_report.json).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.living_brain import LivingBrainEngine  # noqa: E402

SENTENCES = (
    "Ala ma kota, a kot ma Alę.",
    "Łódź leży w środkowej Polsce nad rzeką Ner.",
    "Dlaczego niebo jest niebieskie? Bo światło się rozprasza.",
    "Mama gotuje zupę pomidorową w dużym garnku.",
    "Pies szczeka, gdy ktoś puka do drzwi.",
    "Wisła jest najdłuższą rzeką w Polsce.",
    "Nie wiem, kto wygrał wczorajszy mecz.",
    "Żółw idzie powoli, ale wytrwale do celu.",
)
LAYERS = ("l1", "l2", "pfc")
DEAD, EPILEPSY = 0.005, 0.15


def byte_histogram(text: str, dim: int, device: torch.device) -> torch.Tensor:
    data = torch.tensor(list(text.encode("utf-8")), device=device)
    return torch.bincount(data, minlength=dim)[:dim].float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=10_000)
    ap.add_argument("--sizes", type=int, nargs=3, default=(16384, 16384, 8192))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--signal", type=float, default=None)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--habituation", type=float, default=None)
    ap.add_argument("--out", default="stage1_stability_report.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    use_gpu = torch.cuda.is_available() and not args.cpu
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    engine = LivingBrainEngine(
        target_device="gpu" if use_gpu else "ram",
        memory_budget_mb=8192.0,
        bio_synapse_dtype="fp8",
        max_total_vram_mb=14_000.0,
        use_adlif=True,
        use_dale_projections=True,
        cortical_sizes=tuple(args.sizes),
    )
    dev = engine.device
    if args.signal is not None:
        engine.adlif_signal_gain = args.signal
    if args.noise is not None:
        engine.adlif_noise_std = args.noise
    if args.habituation is not None:
        engine.adlif_habituation_rate = args.habituation
    inputs = [byte_histogram(s, engine.sensory_dim, dev) for s in SENTENCES]

    n = args.ticks
    rates = torch.zeros(n, 3, device=dev)
    ei = torch.zeros(n, 3, 2, device=dev)  # [tick, layer, (E rate, I rate)]
    # Stimulus selectivity: per-sentence spike counts, split by even/odd presentation.
    n_s = len(SENTENCES)
    sel = {layer: torch.zeros(2, n_s, size, device=dev)
           for layer, size in zip(LAYERS, (engine.n_l1, engine.n_l2, engine.n_l3))}
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss
    t0 = time.perf_counter()
    for tick in range(n):
        # 100 ticks of speech (one sentence per 25 ticks), then 50 ticks of silence (DMN).
        idle = tick % 150 >= 100
        sensory = None if idle else inputs[(tick // 25) % len(inputs)]
        engine.cognitive_step(sensory, allow_growth=False, spontaneous=idle)
        for i, layer in enumerate(LAYERS):
            spikes = engine._microcircuits[layer].release > 0
            inh = engine._inhibitory[layer]
            rates[tick, i] = spikes.float().mean()
            ei[tick, i, 0] = spikes[~inh].float().mean()
            ei[tick, i, 1] = spikes[inh].float().mean()
            if not idle and tick >= 1000:
                presentation = tick // 25
                sel[layer][presentation // n_s % 2, presentation % n_s] += spikes.float()
        if tick % 1000 == 999:
            peak_rss = max(peak_rss, proc.memory_info().rss)
            r = rates[tick - 999: tick + 1].mean(0).tolist()
            print(f"tick {tick + 1:6d}  rates L1={r[0]:.4f} L2={r[1]:.4f} PFC={r[2]:.4f}  "
                  f"surprise={engine.surprise_ema:.3f}  NE={engine.neuromod.noradrenaline:.2f}", flush=True)
    if use_gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    rates_c = rates.cpu()
    ei_c = ei.cpu()
    finite = all(
        torch.isfinite(b).all().item()
        for c in engine._microcircuits.values() for b in c.buffers()
    )
    # Alarms on 100-tick windows after a 1000-tick warm-up (single silent ticks are normal for SDR).
    win = rates_c[1000:].reshape(-1, 100, 3).mean(1)

    def selectivity(counts: torch.Tensor) -> dict[str, float]:
        # Cosine of mean-centred patterns: same sentence (even vs odd) vs different sentences.
        a = counts[0] - counts[0].mean(0, keepdim=True)
        b = counts[1] - counts[1].mean(0, keepdim=True)
        sim = torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(b, dim=1).T
        same = sim.diagonal().mean().item()
        diff = (sim.sum() - sim.diagonal().sum()).item() / (n_s * (n_s - 1))
        return {"same": round(same, 4), "different": round(diff, 4)}
    report = {
        "ticks": n,
        "device": str(dev),
        "sizes": {"l1": engine.n_l1, "l2": engine.n_l2, "pfc": engine.n_l3},
        "ms_per_tick": round(1000.0 * elapsed / n, 3),
        "mean_rate": dict(zip(LAYERS, [round(v, 4) for v in rates_c[1000:].mean(0).tolist()])),
        "window_min_rate": dict(zip(LAYERS, [round(v, 4) for v in win.min(0).values.tolist()])),
        "window_max_rate": dict(zip(LAYERS, [round(v, 4) for v in win.max(0).values.tolist()])),
        "tick_max_rate": dict(zip(LAYERS, [round(v, 4) for v in rates_c[1000:].max(0).values.tolist()])),
        "dead_windows": int((win < DEAD).sum()),
        "epilepsy_windows": int((win > EPILEPSY).sum()),
        "e_rate": dict(zip(LAYERS, [round(v, 4) for v in ei_c[1000:, :, 0].mean(0).tolist()])),
        "i_rate": dict(zip(LAYERS, [round(v, 4) for v in ei_c[1000:, :, 1].mean(0).tolist()])),
        "inhibitory_fraction": {k: round(float(v.float().mean()), 4) for k, v in engine._inhibitory.items()},
        "all_state_finite": bool(finite),
        "stimulus_selectivity": {k: selectivity(v) for k, v in sel.items()},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if use_gpu else 0.0,
        "peak_rss_gb": round(peak_rss / 1e9, 3),
    }
    mean_ok = all(0.02 <= v <= 0.05 for v in report["mean_rate"].values())
    report["passed"] = bool(
        finite and mean_ok and report["dead_windows"] == 0 and report["epilepsy_windows"] == 0
    )
    out = Path(__file__).with_name(args.out)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
