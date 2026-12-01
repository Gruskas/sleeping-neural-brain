from __future__ import annotations

import gc
import math
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any

import psutil
import torch
import torch.nn.functional as F

from .basal_ganglia import ThalamoBasalLoop
from .cortical_microcircuit import CorticalMicrocircuit, inhibitory_neurons
from .cuda_ops import CUDA_GRAPH_CAPTURE_LOCK, is_cuda_training_active
from .fp8_synapse import QuantizedSynapseMatrix, resolve_bio_synapse_mode, tensor_or_qmat_bytes
from .neuroscale import ErrorGatedClock, Int4BlockSynapseMatrix, SWBSRSynapseMatrix
from .plasticity import NeuromodulatorBus, SparseEligibilityTracePool, ThreeFactorPlasticity
from .sensory_wernicke import k_wta


MIN_BUDGET_MB = 68.0
MAX_BUDGET_MB = 32768.0  # 32 GB


def trim_process_ram() -> None:
    """
    Reclaim unused CPU RAM pages (PyArrow pool + Python GC + Windows working-set trim).
    Zero impact on GPU VRAM tensors or CUDA throughput!
    """
    gc.collect()
    try:
        import sys as _sys
        if "pyarrow" in _sys.modules:
            _sys.modules["pyarrow"].default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        import ctypes
        import os as _os
        if _os.name == "nt":
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetProcessWorkingSetSize(h, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception:
        pass


def _tensor_bytes(t: Any) -> int:
    if hasattr(t, "nbytes") and callable(t.nbytes):
        return int(t.nbytes())
    return tensor_or_qmat_bytes(t)


def _safe_k_for_size(n: int, ratio: float = 0.04) -> int:
    return max(8, min(n, int(round(n * ratio))))


# Backwards-compatible alias for the upgraded 4-channel NeuromodulatorBus (NE, DA, ACh, 5-HT)
NeuromodulatorState = NeuromodulatorBus


@dataclass
class LivingStepTelemetry:
    surprise: float = 0.0
    surprise_l1: float = 0.0
    surprise_l2: float = 0.0
    surprise_l3: float = 0.0
    predictive_suppression_pct: float = 0.0
    intrinsic_curiosity: float = 0.0
    learning_progress: float = 0.0
    boredom_exploration: bool = False
    neurogenesis_events: int = 0
    neurons_added: int = 0
    pruned_synapses: int = 0
    pruned_episodes: int = 0
    m2_encoded: bool = False
    theta_phase: float = 0.0
    gamma_phase: float = 0.0
    mean_fatigue: float = 0.0
    neuromodulators: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surprise": round(self.surprise, 4),
            "surprise_l1": round(self.surprise_l1, 4),
            "surprise_l2": round(self.surprise_l2, 4),
            "surprise_l3": round(self.surprise_l3, 4),
            "predictive_suppression_pct": round(self.predictive_suppression_pct, 1),
            "intrinsic_curiosity": round(self.intrinsic_curiosity, 4),
            "learning_progress": round(self.learning_progress, 4),
            "boredom_exploration": self.boredom_exploration,
            "neurogenesis_events": self.neurogenesis_events,
            "neurons_added": self.neurons_added,
            "pruned_synapses": self.pruned_synapses,
            "pruned_episodes": self.pruned_episodes,
            "m2_encoded": self.m2_encoded,
            "theta_phase": round(self.theta_phase, 3),
            "gamma_phase": round(self.gamma_phase, 3),
            "mean_fatigue": round(self.mean_fatigue, 4),
            "neuromodulators": dict(self.neuromodulators),
        }


class LivingBrainEngine:
    """
    Biologically Inspired Dynamically Growing Cognitive Architecture ("Living Brain")
    built strictly on local learning rules inside `@torch.no_grad()` (ZERO backpropagation!):

      1. Unbounded Structural Neurogenesis (M1: L1, L2, L3, Assoc; M2: Hippocampus; M4: Basal Ganglia):
         - Zero hardcoded capacity limits; dynamically allocates new neurons & sparse synapses
           when prediction error persists, representations saturate, or novel patterns appear.
         - Balanced by priority pruning & Synaptic Homeostasis (SHY) during sleep & memory pressure.

      2. Hierarchical Predictive Coding & Surprise (L3 -> L2 -> L1):
         - Top-down predictions compared against bottom-up inputs.
         - Predictable signals undergo predictive suppression; high prediction error ("surprise")
           opens plasticity gates and routes novel episodes to M2 (Hippocampus).

      3. Intrinsic Curiosity & Cognitive Openness (M4 — Basal Ganglia):
         - Rewards moderate uncertainty + high learning progress (inverted-U Goldilocks curve),
           avoiding both boring loops and unlearnable noise.
         - When surprise stays too low, actively triggers epistemic exploration of under-explored
           memory regions and new associative links.

      4. Three-Factor Neuromodulated Oja-Hebb Plasticity:
         - Noradrenaline (NA): boosts plasticity & resets attention on sudden context shift.
         - Dopamine (DA): modulates eligibility traces based on M4 curiosity/valence & LP.
         - Acetylcholine (ACh): switches M2 continuously between fast encoding and recall/replay.
         - Offline replay (M2 -> M1) during sleep consolidates episodic traces into slow cortical weights.

      5. Continuous Spontaneous Activity & Homeostasis:
         - Background theta/gamma nested oscillations + k-WTA SDR sparsity (~4%) even without input.
         - Short-term firing-rate fatigue forces natural attention switching; long-term homeostatic
           thresholds stabilize firing rates.

      6. Dynamic Memory Budget Controller (68 MB .. 32 768 MB, live GPU VRAM / System RAM target):
         - Organic growth allowed while usage < 90% of budget (and safe physical hardware ceiling).
         - At 90-95% of budget: pauses net growth and triggers priority pruning & SHY homeostasis.
         - If slider drops below current usage: immediately runs controlled pruning & tensor compaction.
    """

    def __init__(
        self,
        sensory_dim: int = 512,
        target_device: str = "gpu",
        memory_budget_mb: float = 512.0,
        start_background_clock: bool = False,
        bio_synapse_dtype: str = "fp8",
        max_total_vram_mb: float | None = 7168.0,
        use_adlif: bool = False,
        use_dale_projections: bool = False,
        cortical_sizes: tuple[int, int, int] | None = None,
        use_error_gated_clock: bool = False,
        use_int4_synapses: bool = False,
    ) -> None:
        self.lock = threading.RLock()
        self.use_adlif = use_adlif
        self.use_dale_projections = use_dale_projections
        self.use_error_gated_clock = bool(use_error_gated_clock)
        self.use_int4_synapses = bool(use_int4_synapses)
        self.error_clock = ErrorGatedClock(
            l2_period=4,
            pfc_period=8,
            l1_surprise_threshold=0.45,
            ca1_novelty_threshold=0.55,
            ne_spike_threshold=1.55,
        )
        self.last_clock_mode: str = "Graph_Full"
        self.use_cuda_graphs: bool = True
        self._cortical_cuda_graphs: dict[str, torch.cuda.CUDAGraph | None] = {}
        self._cg_bufs: dict[str, torch.Tensor] = {}
        self._last_surprise_l1: float = 0.50
        self._cached_scalars: list[float] = [0.40, 0.40, 0.0, 35.0, 0.0, 0.30, 0.45, 0.0, 0.0]
        self._swbsr_density: float = 0.125
        # AdLIF drive: normalised synaptic signal gain (None = legacy default) and private noise.
        self.adlif_signal_gain: float | None = None
        self.adlif_noise_std: float = 0.32
        # Per-tick rate of slow basal-current habituation (0 disables it).
        self.adlif_habituation_rate: float = 0.0
        self._basal_habituation: dict[str, torch.Tensor] = {}
        self.sensory_dim = int(sensory_dim)
        self.target_device_mode = "gpu" if (target_device == "gpu" and torch.cuda.is_available()) else "ram"
        self.device = torch.device("cuda" if self.target_device_mode == "gpu" else "cpu")
        # Compact working dtype for episodic traces + native FP8 per-row quantization for synaptic matrices
        self.dtype = torch.bfloat16 if (self.device.type == "cpu" or torch.cuda.is_bf16_supported()) else torch.float16
        self.requested_bio_synapse_dtype: str = str(bio_synapse_dtype or "fp8")
        self.bio_synapse_mode: str = resolve_bio_synapse_mode(self.requested_bio_synapse_dtype, self.device)
        self.memory_budget_mb = max(MIN_BUDGET_MB, min(MAX_BUDGET_MB, float(memory_budget_mb)))
        self.max_total_vram_mb: float | None = float(max_total_vram_mb) if max_total_vram_mb is not None else None

        # Biological floor sizes (allows compacting safely down to ~68 MB without breaking structure)
        self.min_l1 = 256
        self.min_l2 = 192
        self.min_l3 = 128
        self.min_assoc = 192
        self.min_m4 = 32

        # Dynamic layer sizes — NO hardcoded upper ceiling!
        self._initial_cortical_sizes = (512, 384, 256)
        if self.use_adlif:
            self._initial_cortical_sizes = (
                (512, 512, 768) if self.use_dale_projections else (512, 384, 512)
            )
        if cortical_sizes is not None:
            sizes = tuple(int(s) for s in cortical_sizes)
            if len(sizes) != 3 or min(sizes) < 5:
                raise ValueError("cortical_sizes must be three population sizes >= 5")
            self._initial_cortical_sizes = sizes
        self.n_l1, self.n_l2, self.n_l3 = self._initial_cortical_sizes
        self.n_assoc = 384
        self.n_m4 = 64

        self.neuromod = NeuromodulatorBus()
        self.basal_ganglia = ThalamoBasalLoop(device=self.device)
        # Verified by tests/test_bio_equivalence.py (5/5 A/B passed): enable Event-Driven Active-Set by default on CUDA
        self.use_event_driven_compute: bool = bool(self.device.type == "cuda")
        self.sleep_pressure: float = 0.0
        self.last_step_ms: float = 0.0
        self.total_synapses_rewired: int = 0
        self.tick_count: int = 0
        self.theta_phase: float = 0.0
        self.gamma_phase: float = 0.0
        self.surprise_ema: float = 0.25
        self.prev_surprise: float = 0.25
        self.high_surprise_streak: int = 0
        self.low_surprise_streak: int = 0

        # Cumulative biological stats
        self.total_neurogenesis_events: int = 0
        self.total_neurons_born: int = 0
        self.total_neurons_pruned: int = 0
        self.total_synapses_pruned: int = 0
        self.total_episodes_pruned: int = 0
        self.total_replay_cycles: int = 0
        self.total_explorations: int = 0
        self.budget_status: str = "ROŚNIE"  # ROŚNIE | HOMEOSTAZA | KOMPAKTOWANIE
        self.last_telemetry = LivingStepTelemetry(neuromodulators=self.neuromod.to_dict())

        self._init_tensors()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._idle_callback: Any | None = None
        self._idle_callback_is_weak: bool = False
        weakref.finalize(self, self._stop_event.set)
        if start_background_clock:
            self.start_spontaneous_clock()

    @torch.no_grad()
    def _init_tensors(self) -> None:
        self._microcircuits: dict[str, CorticalMicrocircuit] = {}
        self._basal_habituation = {}
        dev = self.device
        self.pfc_feedback = torch.zeros(self.sensory_dim, device=dev)
        self._inhibitory = {
            layer: inhibitory_neurons(size, dev)
            for layer, size in (("l1", self.n_l1), ("l2", self.n_l2), ("pfc", self.n_l3))
        }
        dt = self.dtype
        syn_mode = self.bio_synapse_mode

        def _sparse_mat(rows: int, cols: int, density: float = 0.12, scale: float = 0.15) -> QuantizedSynapseMatrix:
            w = torch.randn(rows, cols, device=dev, dtype=torch.float32) * scale
            mask = (torch.rand(rows, cols, device=dev) < density).float()
            w.mul_(mask)
            w = F.normalize(w, dim=-1, eps=1e-6) * scale
            return QuantizedSynapseMatrix.from_tensor(w, mode=syn_mode, device=dev)

        def _primary_cortical_mat(rows: int, cols: int, density: float = 0.18, scale: float = 0.22, seed: int = 42) -> Any:
            if self.use_int4_synapses:
                return SWBSRSynapseMatrix(
                    rows, cols, block_size=16, density=self._swbsr_density,
                    device=dev, quant_4bit=True, seed=seed,
                )
            return _sparse_mat(rows, cols, density=density, scale=scale)

        # ── M1 Hierarchical Cortex (L1 <-> L2 <-> L3 <-> Assoc): FP8 OR True Primary SWBSR+NVFP4 ──
        self.W_in_L1 = _sparse_mat(self.n_l1, self.sensory_dim, density=0.22, scale=0.25)
        self.G_10 = _sparse_mat(self.sensory_dim, self.n_l1, density=0.22, scale=0.20)

        self.W_12 = _primary_cortical_mat(self.n_l2, self.n_l1, density=0.18, scale=0.22, seed=101)
        self.G_21 = _primary_cortical_mat(self.n_l1, self.n_l2, density=0.18, scale=0.20, seed=102)

        self.W_23 = _primary_cortical_mat(self.n_l3, self.n_l2, density=0.18, scale=0.22, seed=103)
        self.G_32 = _primary_cortical_mat(self.n_l2, self.n_l3, density=0.18, scale=0.20, seed=104)

        self.W_3a = _sparse_mat(self.n_assoc, self.n_l3, density=0.20, scale=0.22)
        self.W_assoc_rec = _primary_cortical_mat(self.n_assoc, self.n_assoc, density=0.10, scale=0.10, seed=105)
        self.W_assoc_rec.fill_diagonal_(0.0)

        # Sparse FP16 Eligibility Trace Pools (1-2% active pairs; replaces dense O(N^2) eligibility)
        self.elig_pool_assoc = SparseEligibilityTracePool(capacity=32768, device=dev)
        self.elig_pool_l12 = SparseEligibilityTracePool(capacity=16384, device=dev)
        self.elig_pool_l23 = SparseEligibilityTracePool(capacity=16384, device=dev)
        # Omit legacy E_assoc_rec completely in AdLIF mode (replaced by SparseEligibilityTracePool)
        self.E_assoc_rec = (
            None
            if self.use_adlif
            else QuantizedSynapseMatrix.zeros(self.n_assoc, self.n_assoc, device=dev, mode=syn_mode)
        )

        # Live neuron states, short-term fatigue (firing-rate adaptation), long-term homeostatic thresholds & utility
        self.state_l1 = torch.zeros(self.n_l1, device=dev, dtype=torch.float32)
        self.state_l2 = torch.zeros(self.n_l2, device=dev, dtype=torch.float32)
        self.state_l3 = torch.zeros(self.n_l3, device=dev, dtype=torch.float32)
        self.state_assoc = torch.zeros(self.n_assoc, device=dev, dtype=torch.float32)

        self.fatigue_l1 = torch.zeros(self.n_l1, device=dev, dtype=torch.float32)
        self.fatigue_l2 = torch.zeros(self.n_l2, device=dev, dtype=torch.float32)
        self.fatigue_l3 = torch.zeros(self.n_l3, device=dev, dtype=torch.float32)
        self.fatigue_assoc = torch.zeros(self.n_assoc, device=dev, dtype=torch.float32)

        self.thresh_l1 = torch.zeros(self.n_l1, device=dev, dtype=torch.float32)
        self.thresh_l2 = torch.zeros(self.n_l2, device=dev, dtype=torch.float32)
        self.thresh_l3 = torch.zeros(self.n_l3, device=dev, dtype=torch.float32)
        self.thresh_assoc = torch.zeros(self.n_assoc, device=dev, dtype=torch.float32)

        self.avg_act_l1 = torch.full((self.n_l1,), 0.04, device=dev, dtype=torch.float32)
        self.avg_act_l2 = torch.full((self.n_l2,), 0.04, device=dev, dtype=torch.float32)
        self.avg_act_l3 = torch.full((self.n_l3,), 0.04, device=dev, dtype=torch.float32)
        self.avg_act_assoc = torch.full((self.n_assoc,), 0.04, device=dev, dtype=torch.float32)

        # ── M2 Dynamic Episodic Hippocampus (Unbounded, budget-governed) ─────
        self.m2_assoc_traces = torch.empty((0, self.n_assoc), device=dev, dtype=dt)
        self.m2_sensory_traces = torch.empty((0, self.sensory_dim), device=dev, dtype=dt)
        self.m2_strengths = torch.empty((0,), device=dev, dtype=torch.float32)
        self.m2_surprises = torch.empty((0,), device=dev, dtype=torch.float32)
        self.m2_last_used = torch.empty((0,), device=dev, dtype=torch.int64)
        self.m2_valences = torch.empty((0,), device=dev, dtype=torch.float32)
        self.m2_pinned = torch.empty((0,), device=dev, dtype=torch.bool)

        # ── M4 Basal Ganglia (Intrinsic Curiosity, Striatal Prototypes & Valence)
        m4_init = F.normalize(torch.randn(self.n_m4, self.n_assoc, device=dev, dtype=torch.float32), dim=-1)
        self.m4_prototypes = QuantizedSynapseMatrix.from_tensor(m4_init, mode=syn_mode, device=dev)
        self.m4_visits = torch.zeros(self.n_m4, device=dev, dtype=torch.float32)
        self.m4_err_ema = torch.full((self.n_m4,), 0.45, device=dev, dtype=torch.float32)
        self.m4_values = torch.zeros(self.n_m4, device=dev, dtype=torch.float32)

    # ── Memory Accounting & Dynamic Budget Controller (Pillar 6) ─────────────
    def living_memory_bytes(self) -> int:
        tensors = [
            self.W_in_L1, self.G_10, self.W_12, self.G_21, self.W_23, self.G_32,
            self.W_3a, self.W_assoc_rec,
            *([] if self.E_assoc_rec is None else [self.E_assoc_rec]),
            self.state_l1, self.state_l2, self.state_l3, self.state_assoc, self.pfc_feedback,
            self.fatigue_l1, self.fatigue_l2, self.fatigue_l3, self.fatigue_assoc,
            self.thresh_l1, self.thresh_l2, self.thresh_l3, self.thresh_assoc,
            self.avg_act_l1, self.avg_act_l2, self.avg_act_l3, self.avg_act_assoc,
            self.m2_assoc_traces, self.m2_sensory_traces,
            self.m2_strengths, self.m2_surprises, self.m2_last_used, self.m2_valences, self.m2_pinned,
            self.m4_prototypes, self.m4_visits, self.m4_err_ema, self.m4_values,
        ]
        tensors.extend(
            buffer for circuit in self._microcircuits.values() for buffer in circuit.buffers()
        )
        tensors.extend(self._inhibitory.values())
        pool_bytes = (
            self.elig_pool_assoc.nbytes()
            + self.elig_pool_l12.nbytes()
            + self.elig_pool_l23.nbytes()
        )
        return sum(_tensor_bytes(t) for t in tensors) + pool_bytes

    def living_memory_mb(self) -> float:
        return round(self.living_memory_bytes() / (1024.0 * 1024.0), 2)

    def hardware_memory_stats(self) -> dict[str, float]:
        proc_rss_mb = round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)
        sys_total_mb = round(psutil.virtual_memory().total / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available():
            gpu_alloc_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1)
            gpu_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1)
        else:
            gpu_alloc_mb = 0.0
            gpu_total_mb = 0.0
        return {
            "living_mb": self.living_memory_mb(),
            "gpu_allocated_mb": gpu_alloc_mb,
            "gpu_total_mb": gpu_total_mb,
            "ram_rss_mb": proc_rss_mb,
            "ram_total_mb": sys_total_mb,
        }

    def effective_budget_mb(self) -> float:
        """
        Effective ceiling honoring the user's slider (68 MB .. 32 768 MB) while ALSO
        guarding against physical hardware OOM on GPU (leaving headroom for PyTorch allocator).
        """
        hw = self.hardware_memory_stats()
        if self.target_device_mode == "gpu" and hw["gpu_total_mb"] > 0:
            # Honor BOTH physical GPU ceiling AND global max_total_vram_mb (default 7.0 GB)
            # leaving >= 1.5 GB headroom for training/sleep activations inside the global cap!
            other_gpu_mb = max(0.0, hw["gpu_allocated_mb"] - hw["living_mb"])
            vram_ceiling = hw["gpu_total_mb"] * 0.90
            if self.max_total_vram_mb is not None:
                vram_ceiling = min(vram_ceiling, max(MIN_BUDGET_MB, self.max_total_vram_mb - 1536.0))
            max_safe_living_gpu = max(MIN_BUDGET_MB, vram_ceiling - other_gpu_mb)
            return round(min(self.memory_budget_mb, max_safe_living_gpu), 2)
        if hw["ram_total_mb"] > 0:
            max_safe_ram = max(MIN_BUDGET_MB, hw["ram_total_mb"] * 0.85)
            return round(min(self.memory_budget_mb, max_safe_ram), 2)
        return round(self.memory_budget_mb, 2)

    def budget_utilization_ratio(self) -> float:
        eff = max(MIN_BUDGET_MB, self.effective_budget_mb())
        return self.living_memory_mb() / eff

    def active_synapses_count(self) -> int:
        with self.lock:
            return int(
                self.W_in_L1.count_nonzero()
                + self.W_12.count_nonzero()
                + self.W_23.count_nonzero()
                + self.W_3a.count_nonzero()
                + self.W_assoc_rec.count_nonzero()
            )

    def total_neurons_count(self) -> int:
        return int(self.n_l1 + self.n_l2 + self.n_l3 + self.n_assoc + self.n_m4)

    @torch.no_grad()
    def set_memory_budget(
        self,
        budget_mb: float | None = None,
        target_device: str | None = None,
    ) -> dict[str, Any]:
        """
        Live UI slider & device selector handler (68 MB .. 32 768 MB, GPU VRAM or System RAM).
        If the user lowers the slider below current usage, immediately runs controlled pruning
        and tensor compaction so the brain safely shrinks to the new limit without OOM!
        """
        with self.lock:
            if target_device in ("gpu", "ram"):
                want_gpu = (target_device == "gpu") and torch.cuda.is_available()
                new_mode = "gpu" if want_gpu else "ram"
                if new_mode != self.target_device_mode:
                    self._migrate_device(new_mode)

            if budget_mb is not None:
                self.memory_budget_mb = max(MIN_BUDGET_MB, min(MAX_BUDGET_MB, float(budget_mb)))

            compacted = self.enforce_memory_budget()
            return {
                "memory_budget_mb": round(self.memory_budget_mb, 1),
                "effective_budget_mb": self.effective_budget_mb(),
                "target_device": self.target_device_mode,
                "living_mb": self.living_memory_mb(),
                "budget_status": self.budget_status,
                **compacted,
            }

    @torch.no_grad()
    def _migrate_device(self, new_mode: str) -> None:
        new_dev = torch.device("cuda" if (new_mode == "gpu" and torch.cuda.is_available()) else "cpu")
        new_dt = torch.bfloat16 if (new_dev.type == "cpu" or torch.cuda.is_bf16_supported()) else torch.float16
        new_syn_mode = resolve_bio_synapse_mode(self.requested_bio_synapse_dtype, new_dev)
        qmat_names = [
            "W_in_L1", "G_10", "W_12", "G_21", "W_23", "G_32",
            "W_3a", "W_assoc_rec", "E_assoc_rec", "m4_prototypes",
        ]
        m2_mat_names = ["m2_assoc_traces", "m2_sensory_traces"]
        vec_names = [
            "state_l1", "state_l2", "state_l3", "state_assoc", "pfc_feedback",
            "fatigue_l1", "fatigue_l2", "fatigue_l3", "fatigue_assoc",
            "thresh_l1", "thresh_l2", "thresh_l3", "thresh_assoc",
            "avg_act_l1", "avg_act_l2", "avg_act_l3", "avg_act_assoc",
            "m2_strengths", "m2_surprises", "m2_last_used", "m2_valences", "m2_pinned",
            "m4_visits", "m4_err_ema", "m4_values",
        ]
        for name in qmat_names:
            val = getattr(self, name, None)
            if val is not None:
                setattr(self, name, val.to(device=new_dev, mode=new_syn_mode).contiguous())
        for name in m2_mat_names:
            setattr(self, name, getattr(self, name).to(device=new_dev, dtype=new_dt).contiguous())
        for name in vec_names:
            setattr(self, name, getattr(self, name).to(device=new_dev).contiguous())
        for circuit in self._microcircuits.values():
            circuit.to(new_dev)
        self._inhibitory = {layer: mask.to(new_dev) for layer, mask in self._inhibitory.items()}
        self.elig_pool_assoc.to(new_dev)
        self.elig_pool_l12.to(new_dev)
        self.elig_pool_l23.to(new_dev)
        self.basal_ganglia.to(new_dev)
        self.target_device_mode = new_mode
        self.device = new_dev
        self.dtype = new_dt
        self.bio_synapse_mode = new_syn_mode
        self._invalidate_cuda_graphs()
        self._sync_int4_mirrors()
        trim_process_ram()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def enforce_memory_budget(self) -> dict[str, int]:
        """
        Enforce Pillar 6 dynamic memory policy:
          - < 90% budget: status = ROŚNIE (organic growth enabled)
          - 90% .. 100% budget: status = HOMEOSTAZA (pause growth, run priority SHY + M2 pruning)
          - > 100% budget (e.g. slider dragged down): status = KOMPAKTOWANIE (immediate controlled
            pruning & tensor compaction of M2 episodes + least-active M1/M4 neurons until under limit!)
        """
        pruned_syn = 0
        pruned_ep = 0
        pruned_neu = 0

        ratio = self.budget_utilization_ratio()
        if ratio < 0.90:
            self.budget_status = "ROŚNIE"
            return {"pruned_synapses": 0, "pruned_episodes": 0, "pruned_neurons": 0}

        if ratio <= 1.0:
            self.budget_status = "HOMEOSTAZA"
            pruned_syn += self._prune_weak_synapses(eps=0.015)
            pruned_ep += self._prune_weak_episodes(fraction=0.15)
            return {"pruned_synapses": pruned_syn, "pruned_episodes": pruned_ep, "pruned_neurons": 0}

        # Over budget (> 100%): Immediate controlled compaction!
        self.budget_status = "KOMPAKTOWANIE"
        for _ in range(16):
            if self.budget_utilization_ratio() <= 0.92:
                break
            # 1) First prune weakest unpinned M2 episodes
            ep_n = self._prune_weak_episodes(fraction=0.35)
            pruned_ep += ep_n
            # 2) Prune weak M1 synapses
            pruned_syn += self._prune_weak_synapses(eps=0.025)
            if self.budget_utilization_ratio() <= 0.92:
                break
            # 3) Compact least-active neurons in M1 (L1/L2/L3/Assoc) and M4 down toward biological floor
            n_removed = self._compact_least_active_neurons(shrink_factor=0.78)
            pruned_neu += n_removed
            if ep_n == 0 and n_removed == 0:
                break

        trim_process_ram()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        ratio_after = self.budget_utilization_ratio()
        self.budget_status = "ROŚNIE" if ratio_after < 0.90 else ("HOMEOSTAZA" if ratio_after <= 1.0 else "KOMPAKTOWANIE")
        return {
            "pruned_synapses": pruned_syn,
            "pruned_episodes": pruned_ep,
            "pruned_neurons": pruned_neu,
        }

    @torch.no_grad()
    def _prune_weak_synapses(self, eps: float = 0.012, downscale: float = 0.96) -> int:
        pruned = 0
        for name in ("W_in_L1", "W_12", "W_23", "W_3a", "W_assoc_rec"):
            w = getattr(self, name)
            res = w.apply_shy_prune(downscale=downscale, eps=eps, zero_diag=(name == "W_assoc_rec"))
            pruned += max(0, int(res["pruned_synapses"]))
        self.total_synapses_pruned = max(0, int(self.total_synapses_pruned) + pruned)
        return pruned

    @torch.no_grad()
    def _prune_weak_episodes(self, fraction: float = 0.20) -> int:
        m = int(self.m2_assoc_traces.shape[0])
        if m == 0:
            return 0
        pinned_idx = torch.nonzero(self.m2_pinned, as_tuple=False).squeeze(-1)
        unpinned_idx = torch.nonzero(~self.m2_pinned, as_tuple=False).squeeze(-1)
        u_count = int(unpinned_idx.numel())
        if u_count == 0:
            return 0
        if m <= 8 and int(pinned_idx.numel()) == 0:
            return 0
        drop_n = max(1, int(round(u_count * fraction)))
        min_unpinned = 0 if (int(pinned_idx.numel()) > 0 and fraction >= 0.30) else min(4, u_count)
        keep_unpinned_n = max(min_unpinned, u_count - drop_n)
        if keep_unpinned_n >= u_count:
            return 0
        # Retention depends on strength, surprise, and valence — never on age/recency
        priority = self.m2_strengths + 0.6 * self.m2_surprises + 0.3 * self.m2_valences
        if keep_unpinned_n > 0:
            u_prio = priority.index_select(0, unpinned_idx)
            top_rel = torch.topk(u_prio, k=keep_unpinned_n, largest=True, sorted=False).indices
            keep_u = unpinned_idx.index_select(0, top_rel)
            keep_idx = torch.cat([pinned_idx, keep_u], dim=0)
        else:
            keep_idx = pinned_idx
        keep_idx, _ = torch.sort(keep_idx)
        self.m2_assoc_traces = self.m2_assoc_traces.index_select(0, keep_idx).contiguous()
        self.m2_sensory_traces = self.m2_sensory_traces.index_select(0, keep_idx).contiguous()
        self.m2_strengths = self.m2_strengths.index_select(0, keep_idx).contiguous()
        self.m2_surprises = self.m2_surprises.index_select(0, keep_idx).contiguous()
        self.m2_last_used = self.m2_last_used.index_select(0, keep_idx).contiguous()
        self.m2_valences = self.m2_valences.index_select(0, keep_idx).contiguous()
        self.m2_pinned = self.m2_pinned.index_select(0, keep_idx).contiguous()
        removed = m - int(keep_idx.numel())
        self.total_episodes_pruned += removed
        return removed

    @torch.no_grad()
    def _compact_least_active_neurons(self, shrink_factor: float = 0.80) -> int:
        removed_total = 0

        def _select_keep(
            activity: torch.Tensor, w_row: torch.Tensor, cur_n: int, min_n: int,
            layer: str | None = None,
        ) -> torch.Tensor | None:
            if cur_n <= min_n:
                return None
            new_n = max(min_n, int(round(cur_n * shrink_factor)))
            if new_n >= cur_n:
                return None
            utility = activity + 0.5 * (
                w_row.row_abs_mean() if isinstance(w_row, SWBSRSynapseMatrix) else w_row.float().abs().mean(dim=-1)
            )
            if layer is not None and (self.use_adlif or self.use_dale_projections):
                inhibitory = self._inhibitory[layer]
                n_exc = round(new_n * 0.8)
                exc = utility.masked_fill(inhibitory, -torch.inf).topk(n_exc).indices
                inh = utility.masked_fill(~inhibitory, -torch.inf).topk(new_n - n_exc).indices
                return torch.cat((exc, inh)).sort().values
            idx = torch.topk(utility, k=new_n, largest=True, sorted=False).indices
            idx, _ = torch.sort(idx)
            return idx

        # Compact L1
        idx1 = _select_keep(self.avg_act_l1, self.W_in_L1, self.n_l1, self.min_l1, "l1")
        if idx1 is not None:
            removed_total += self.n_l1 - int(idx1.numel())
            self.n_l1 = int(idx1.numel())
            self._resize_population("l1", self.n_l1, idx1)
            self.W_in_L1 = self.W_in_L1.index_select(0, idx1).contiguous()
            self.G_10 = self.G_10.index_select(1, idx1).contiguous()
            self.W_12 = self.W_12.index_select(1, idx1).contiguous()
            self.G_21 = self.G_21.index_select(0, idx1).contiguous()
            self.state_l1 = self.state_l1.index_select(0, idx1).contiguous()
            self.fatigue_l1 = self.fatigue_l1.index_select(0, idx1).contiguous()
            self.thresh_l1 = self.thresh_l1.index_select(0, idx1).contiguous()
            self.avg_act_l1 = self.avg_act_l1.index_select(0, idx1).contiguous()

        # Compact L2
        idx2 = _select_keep(self.avg_act_l2, self.W_12, self.n_l2, self.min_l2, "l2")
        if idx2 is not None:
            removed_total += self.n_l2 - int(idx2.numel())
            self.n_l2 = int(idx2.numel())
            self._resize_population("l2", self.n_l2, idx2)
            self.W_12 = self.W_12.index_select(0, idx2).contiguous()
            self.G_21 = self.G_21.index_select(1, idx2).contiguous()
            self.W_23 = self.W_23.index_select(1, idx2).contiguous()
            self.G_32 = self.G_32.index_select(0, idx2).contiguous()
            self.state_l2 = self.state_l2.index_select(0, idx2).contiguous()
            self.fatigue_l2 = self.fatigue_l2.index_select(0, idx2).contiguous()
            self.thresh_l2 = self.thresh_l2.index_select(0, idx2).contiguous()
            self.avg_act_l2 = self.avg_act_l2.index_select(0, idx2).contiguous()

        # Compact L3
        idx3 = _select_keep(self.avg_act_l3, self.W_23, self.n_l3, self.min_l3, "pfc")
        if idx3 is not None:
            removed_total += self.n_l3 - int(idx3.numel())
            self.n_l3 = int(idx3.numel())
            self._resize_population("pfc", self.n_l3, idx3)
            self.W_23 = self.W_23.index_select(0, idx3).contiguous()
            self.G_32 = self.G_32.index_select(1, idx3).contiguous()
            self.W_3a = self.W_3a.index_select(1, idx3).contiguous()
            self.state_l3 = self.state_l3.index_select(0, idx3).contiguous()
            self.fatigue_l3 = self.fatigue_l3.index_select(0, idx3).contiguous()
            self.thresh_l3 = self.thresh_l3.index_select(0, idx3).contiguous()
            self.avg_act_l3 = self.avg_act_l3.index_select(0, idx3).contiguous()

        # Compact Associative Hub (and aligned M2/M4 columns, protecting neurons carrying pinned M2 traces!)
        assoc_activity = self.avg_act_assoc
        if self.m2_assoc_traces.shape[0] > 0 and bool(self.m2_pinned.any().item()):
            pin_imp = self.m2_assoc_traces[self.m2_pinned].float().abs().mean(dim=0)
            assoc_activity = assoc_activity + 1.5 * pin_imp
        idxa = _select_keep(assoc_activity, self.W_3a, self.n_assoc, self.min_assoc)
        if idxa is not None:
            removed_total += self.n_assoc - int(idxa.numel())
            self.n_assoc = int(idxa.numel())
            self.W_3a = self.W_3a.select_rows(idxa)
            self.W_assoc_rec = self.W_assoc_rec.select_square(idxa, zero_diag=True)
            if self.E_assoc_rec is not None and int(idxa.max().item()) < self.E_assoc_rec.shape[0]:
                self.E_assoc_rec = self.E_assoc_rec.select_square(idxa, zero_diag=False)
            self.elig_pool_assoc.invalidate_oob(self.n_assoc, self.n_assoc)
            self.state_assoc = self.state_assoc.index_select(0, idxa).contiguous()
            self.fatigue_assoc = self.fatigue_assoc.index_select(0, idxa).contiguous()
            self.thresh_assoc = self.thresh_assoc.index_select(0, idxa).contiguous()
            self.avg_act_assoc = self.avg_act_assoc.index_select(0, idxa).contiguous()
            if self.m2_assoc_traces.shape[0] > 0:
                self.m2_assoc_traces = F.normalize(
                    self.m2_assoc_traces.index_select(1, idxa).float(), dim=-1, eps=1e-6
                ).to(dtype=self.dtype).contiguous()
            else:
                self.m2_assoc_traces = torch.empty((0, self.n_assoc), device=self.device, dtype=self.dtype)
            m4_comp = F.normalize(self.m4_prototypes.select_cols(idxa).float(), dim=-1, eps=1e-6)
            self.m4_prototypes = QuantizedSynapseMatrix.from_tensor(m4_comp, mode=self.bio_synapse_mode, device=self.device)

        # Compact M4 Basal Ganglia units
        if self.n_m4 > self.min_m4:
            new_m4 = max(self.min_m4, int(round(self.n_m4 * shrink_factor)))
            if new_m4 < self.n_m4:
                keep_m4 = torch.topk(self.m4_visits + self.m4_values.abs(), k=new_m4, largest=True, sorted=False).indices
                keep_m4, _ = torch.sort(keep_m4)
                removed_total += self.n_m4 - new_m4
                self.n_m4 = new_m4
                self.m4_prototypes = self.m4_prototypes.index_select(0, keep_m4).contiguous()
                self.m4_visits = self.m4_visits.index_select(0, keep_m4).contiguous()
                self.m4_err_ema = self.m4_err_ema.index_select(0, keep_m4).contiguous()
                self.m4_values = self.m4_values.index_select(0, keep_m4).contiguous()

        self.total_neurons_pruned += removed_total
        if removed_total > 0:
            self._invalidate_cuda_graphs()
            self._sync_int4_mirrors()
        return removed_total

    # ── Pillar 1: Structural Neurogenesis (Unbounded Organic Growth!) ────────
    @torch.no_grad()
    def grow_structure(
        self,
        add_l1: int = 128,
        add_l2: int = 96,
        add_l3: int = 64,
        add_assoc: int = 96,
        add_m4: int = 32,
        seed_input: torch.Tensor | None = None,
    ) -> int:
        """
        Real structural neurogenesis: dynamically allocates new neurons & sparse synapses
        across M1 (L1, L2, L3, Assoc) and M4 (Basal Ganglia), gated ONLY by the dynamic
        memory budget (< 90% of slider limit and physical hardware ceiling).
        """
        with self.lock:
            if self.budget_utilization_ratio() >= 0.90:
                self.enforce_memory_budget()
                return 0

            dev = self.device
            dt = self.dtype

            def _sparse_block_f32(rows: int, cols: int, density: float = 0.14, scale: float = 0.16) -> torch.Tensor:
                w = torch.randn(rows, cols, device=dev, dtype=torch.float32) * scale
                mask = (torch.rand(rows, cols, device=dev) < density).float()
                w.mul_(mask)
                return w

            born = 0

            # Grow L1
            if add_l1 > 0:
                new_in = _sparse_block_f32(add_l1, self.sensory_dim, density=0.22, scale=0.22)
                if seed_input is not None and seed_input.numel() == self.sensory_dim:
                    # Bias newborn L1 receptive fields gently toward the surprising stimulus!
                    s_vec = F.normalize(seed_input.to(device=dev, dtype=torch.float32).reshape(1, -1), dim=-1)
                    new_in = F.normalize(new_in + 0.35 * s_vec, dim=-1, eps=1e-6) * 0.25
                self.W_in_L1 = self.W_in_L1.cat_rows(new_in)
                self.G_10 = self.G_10.cat_cols(_sparse_block_f32(self.sensory_dim, add_l1, 0.20, 0.18))
                self.W_12 = self.W_12.cat_cols(_sparse_block_f32(self.n_l2, add_l1, 0.16, 0.18))
                self.G_21 = self.G_21.cat_rows(_sparse_block_f32(add_l1, self.n_l2, 0.16, 0.18))
                self.state_l1 = torch.cat([self.state_l1, torch.zeros(add_l1, device=dev)], dim=0)
                self.fatigue_l1 = torch.cat([self.fatigue_l1, torch.zeros(add_l1, device=dev)], dim=0)
                self.thresh_l1 = torch.cat([self.thresh_l1, torch.zeros(add_l1, device=dev)], dim=0)
                self.avg_act_l1 = torch.cat([self.avg_act_l1, torch.full((add_l1,), 0.04, device=dev)], dim=0)
                self.n_l1 += add_l1
                self._resize_population("l1", self.n_l1)
                born += add_l1

            # Grow L2
            if add_l2 > 0:
                self.W_12 = self.W_12.cat_rows(_sparse_block_f32(add_l2, self.n_l1, 0.16, 0.20))
                self.G_21 = self.G_21.cat_cols(_sparse_block_f32(self.n_l1, add_l2, 0.16, 0.18))
                self.W_23 = self.W_23.cat_cols(_sparse_block_f32(self.n_l3, add_l2, 0.16, 0.18))
                self.G_32 = self.G_32.cat_rows(_sparse_block_f32(add_l2, self.n_l3, 0.16, 0.18))
                self.state_l2 = torch.cat([self.state_l2, torch.zeros(add_l2, device=dev)], dim=0)
                self.fatigue_l2 = torch.cat([self.fatigue_l2, torch.zeros(add_l2, device=dev)], dim=0)
                self.thresh_l2 = torch.cat([self.thresh_l2, torch.zeros(add_l2, device=dev)], dim=0)
                self.avg_act_l2 = torch.cat([self.avg_act_l2, torch.full((add_l2,), 0.04, device=dev)], dim=0)
                self.n_l2 += add_l2
                self._resize_population("l2", self.n_l2)
                born += add_l2

            # Grow L3
            if add_l3 > 0:
                self.W_23 = self.W_23.cat_rows(_sparse_block_f32(add_l3, self.n_l2, 0.16, 0.20))
                self.G_32 = self.G_32.cat_cols(_sparse_block_f32(self.n_l2, add_l3, 0.16, 0.18))
                self.W_3a = self.W_3a.cat_cols(_sparse_block_f32(self.n_assoc, add_l3, 0.18, 0.18))
                self.state_l3 = torch.cat([self.state_l3, torch.zeros(add_l3, device=dev)], dim=0)
                self.fatigue_l3 = torch.cat([self.fatigue_l3, torch.zeros(add_l3, device=dev)], dim=0)
                self.thresh_l3 = torch.cat([self.thresh_l3, torch.zeros(add_l3, device=dev)], dim=0)
                self.avg_act_l3 = torch.cat([self.avg_act_l3, torch.full((add_l3,), 0.04, device=dev)], dim=0)
                self.n_l3 += add_l3
                self._resize_population("pfc", self.n_l3)
                born += add_l3

            # Grow Associative Hub + expand aligned M2 episodic columns & M4 prototype columns
            if add_assoc > 0:
                old_a = self.n_assoc
                new_a = old_a + add_assoc
                self.W_3a = self.W_3a.cat_rows(_sparse_block_f32(add_assoc, self.n_l3, 0.18, 0.20))
                self.W_assoc_rec = self.W_assoc_rec.grow_square(
                    bottom_left=_sparse_block_f32(add_assoc, old_a, 0.08, 0.08),
                    top_right=_sparse_block_f32(old_a, add_assoc, 0.08, 0.08),
                    bottom_right=_sparse_block_f32(add_assoc, add_assoc, 0.08, 0.08),
                    zero_diag=True,
                )
                if self.E_assoc_rec is not None and self.E_assoc_rec.shape[0] == old_a:
                    self.E_assoc_rec = self.E_assoc_rec.grow_square(
                        bottom_left=torch.zeros((add_assoc, old_a), device=dev, dtype=torch.float32),
                        top_right=torch.zeros((old_a, add_assoc), device=dev, dtype=torch.float32),
                        bottom_right=torch.zeros((add_assoc, add_assoc), device=dev, dtype=torch.float32),
                        zero_diag=False,
                    )

                self.state_assoc = torch.cat([self.state_assoc, torch.zeros(add_assoc, device=dev)], dim=0)
                self.fatigue_assoc = torch.cat([self.fatigue_assoc, torch.zeros(add_assoc, device=dev)], dim=0)
                self.thresh_assoc = torch.cat([self.thresh_assoc, torch.zeros(add_assoc, device=dev)], dim=0)
                self.avg_act_assoc = torch.cat([self.avg_act_assoc, torch.full((add_assoc,), 0.04, device=dev)], dim=0)

                if self.m2_assoc_traces.shape[0] > 0:
                    pad_m2 = torch.zeros((self.m2_assoc_traces.shape[0], add_assoc), device=dev, dtype=dt)
                    self.m2_assoc_traces = torch.cat([self.m2_assoc_traces, pad_m2], dim=1).contiguous()
                else:
                    self.m2_assoc_traces = torch.empty((0, new_a), device=dev, dtype=dt)

                self.m4_prototypes = self.m4_prototypes.cat_cols(
                    torch.zeros((self.n_m4, add_assoc), device=dev, dtype=torch.float32)
                )

                self.n_assoc = new_a
                born += add_assoc

            # Grow M4 Basal Ganglia striatal units
            if add_m4 > 0:
                new_proto = F.normalize(
                    torch.randn(add_m4, self.n_assoc, device=dev, dtype=torch.float32), dim=-1
                )
                self.m4_prototypes = self.m4_prototypes.cat_rows(new_proto)
                self.m4_visits = torch.cat([self.m4_visits, torch.zeros(add_m4, device=dev)], dim=0)
                self.m4_err_ema = torch.cat([self.m4_err_ema, torch.full((add_m4,), 0.45, device=dev)], dim=0)
                self.m4_values = torch.cat([self.m4_values, torch.zeros(add_m4, device=dev)], dim=0)
                self.n_m4 += add_m4
                born += add_m4

            if born > 0:
                self.total_neurogenesis_events += 1
                self.total_neurons_born += born
                self._invalidate_cuda_graphs()
                self._sync_int4_mirrors()
            self.enforce_memory_budget()
            return born

    # ── Core Biological Cognitive Step (Pillars 2, 3, 4, 5 — ZERO Backprop!) ─
    @torch.no_grad()
    def _project_sensory(self, sensory_vec: torch.Tensor | None) -> torch.Tensor:
        if sensory_vec is None:
            # Spontaneous resting-state drive (Default Mode Network): top-down prediction
            # gently drifts via unit-norm theta/gamma spontaneous fluctuations (never 5x noise!)
            osc = 0.55 + 0.30 * math.sin(self.theta_phase) + 0.15 * math.sin(self.gamma_phase)
            noise_unit = F.normalize(
                torch.randn(self.sensory_dim, device=self.device, dtype=torch.float32), dim=-1, eps=1e-6
            )
            raw = noise_unit * (0.35 * osc)
            if self.state_l1.abs().max().item() > 1e-6:
                pred_unit = F.normalize(
                    self._cortical_projection(self.G_10, self.state_l1, "l1"), dim=-1, eps=1e-6
                )
                raw = raw + 0.78 * pred_unit
            return F.normalize(raw, dim=-1, eps=1e-6)

        v = sensory_vec.to(device=self.device, dtype=torch.float32).reshape(-1)
        if v.numel() == self.sensory_dim:
            return F.normalize(v, dim=-1, eps=1e-6)
        # Adaptive deterministic folding into sensory_dim (no fixed input dim mismatch!)
        if v.numel() > self.sensory_dim:
            # Chunk-average folding preserves all input dimensions
            pad = (-v.numel()) % self.sensory_dim
            if pad > 0:
                v = F.pad(v, (0, pad))
            folded = v.view(-1, self.sensory_dim).mean(dim=0)
            return F.normalize(folded, dim=-1, eps=1e-6)
        padded = F.pad(v, (0, self.sensory_dim - v.numel()))
        return F.normalize(padded, dim=-1, eps=1e-6)

    @torch.no_grad()
    def get_cortical_association_vector(self, top_k_m2: int = 3) -> torch.Tensor:
        """
        Build a size-independent associative readout combining live `state_assoc`
        with the softmax-weighted average of the top-k (default 3) most strongly
        activated episodic traces from `m2_assoc_traces` for direct Z* projection.
        """
        with self.lock:
            state = self.state_assoc.detach().float()
            state_norm = float(state.norm().item())
            has_state = state_norm > 1e-6
            state_unit = (state / state_norm) if has_state else torch.zeros_like(state)

            m = int(self.m2_assoc_traces.shape[0])
            if m == 0:
                return state_unit

            m2_f = self.m2_assoc_traces.detach().float()
            if has_state:
                sims = m2_f @ state_unit
            else:
                sims = self.m2_strengths.detach().float()

            k = min(max(1, int(top_k_m2)), m)
            top_vals, top_idx = torch.topk(sims, k=k, largest=True, sorted=True)
            weights = F.softmax(6.0 * top_vals, dim=0)
            top_traces = m2_f.index_select(0, top_idx)
            m2_weighted = (weights.unsqueeze(1) * top_traces).sum(dim=0)
            m2_weighted = F.normalize(m2_weighted, dim=-1, eps=1e-6)

            if not has_state:
                return m2_weighted
            return F.normalize(0.65 * state_unit + 0.35 * m2_weighted, dim=-1, eps=1e-6)

    @torch.no_grad()
    def _resize_population(
        self, layer: str, size: int, keep: torch.Tensor | None = None
    ) -> None:
        if not (self.use_adlif or self.use_dale_projections):
            self._inhibitory[layer] = inhibitory_neurons(size, self.device)
            return
        previous = self._inhibitory[layer]
        if keep is None:
            count = size - round(size * 0.8) - int(previous.count_nonzero())
            newborn = inhibitory_neurons(size - previous.numel(), self.device, count)
            inhibitory = torch.cat((previous, newborn))
        else:
            inhibitory = previous.index_select(0, keep)
        self._inhibitory[layer] = inhibitory

        circuit = self._microcircuits.get(layer)
        if circuit is not None:
            resized = CorticalMicrocircuit(size, self.device, inhibitory=inhibitory)
            for key, old in circuit.state_dict().items():
                new = getattr(resized, key)
                if keep is None:
                    new[:old.numel()].copy_(old)
                else:
                    new.copy_(old.index_select(0, keep))
            self._microcircuits[layer] = resized

    @property
    def _int4_mirrors(self) -> dict[str, SWBSRSynapseMatrix]:
        """Compatibility view of active primary SWBSR+NVFP4 cortical matrices (zero duplicate memory!)."""
        return {
            name: getattr(self, name)
            for name in ("W_12", "W_23", "G_21", "G_32")
            if isinstance(getattr(self, name, None), SWBSRSynapseMatrix)
        }

    @torch.no_grad()
    def _sync_int4_mirrors(self, names: tuple[str, ...] = ("W_12", "W_23", "G_21", "G_32", "W_assoc_rec")) -> None:
        """Convert primary cortical matrices in-place to match `self.use_int4_synapses` without duplicating weights."""
        for idx, name in enumerate(names):
            mat = getattr(self, name, None)
            if mat is None:
                continue
            if self.use_int4_synapses and not isinstance(mat, SWBSRSynapseMatrix):
                sw = SWBSRSynapseMatrix.from_dense_tensor(
                    mat.dequant_all(), block_size=16, density=self._swbsr_density, device=self.device, seed=200 + idx
                )
                if name == "W_assoc_rec":
                    sw.fill_diagonal_(0.0)
                setattr(self, name, sw)
            elif (not self.use_int4_synapses) and isinstance(mat, SWBSRSynapseMatrix):
                qm = QuantizedSynapseMatrix.from_tensor(
                    mat.to_dense_f32(), mode=self.bio_synapse_mode, device=self.device
                )
                if name == "W_assoc_rec":
                    qm.fill_diagonal_(0.0)
                setattr(self, name, qm)

    @torch.no_grad()
    def set_error_gated_clock(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            self.use_error_gated_clock = bool(enabled)
            self._invalidate_cuda_graphs()
            return {
                "use_error_gated_clock": self.use_error_gated_clock,
                "last_clock_mode": self.last_clock_mode,
                "error_clock_counts": dict(self.error_clock.graph_counts),
            }

    @torch.no_grad()
    def set_int4_synapses(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            want = bool(enabled)
            if want != self.use_int4_synapses:
                self.use_int4_synapses = want
                self._sync_int4_mirrors()
                self._invalidate_cuda_graphs()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            return {
                "use_int4_synapses": self.use_int4_synapses,
                "synapse_storage_mode": "SWBSR+NVFP4" if self.use_int4_synapses else self.bio_synapse_mode.upper(),
                "living_mb": self.living_memory_mb(),
            }

    def _invalidate_cuda_graphs(self) -> None:
        """Invalidate captured cortical CUDA Graphs after any resize, device migration, or mode switch."""
        self._cortical_cuda_graphs.clear()
        self._cg_bufs.clear()

    def _cortical_projection(
        self,
        matrix: Any,
        source: torch.Tensor,
        layer: str,
        *,
        matrix_name: str | None = None,
        dense_source: bool = False,
    ) -> torch.Tensor:
        inh = self._inhibitory[layer] if self.use_dale_projections else None
        if isinstance(matrix, SWBSRSynapseMatrix):
            return matrix.matvec(source, inhibitory=inh)
        if self.use_event_driven_compute and (not dense_source):
            return matrix.event_driven_matvec(source, inhibitory=inh)
        if self.use_dale_projections:
            return matrix.dale_matvec(source, self._inhibitory[layer])
        return matrix.matvec(source)

    @torch.no_grad()
    def accept_associative_feedback(self, columns: torch.Tensor) -> None:
        if self.use_adlif:
            with self.lock:
                self.pfc_feedback.copy_(self._project_sensory(columns))

    @torch.no_grad()
    def _ensure_adlif_microcircuits(self) -> None:
        """Ensure L1/L2/PFC CorticalMicrocircuits exist before CUDA Graph capture."""
        if not self.use_adlif:
            return
        for layer, sz in (("l1", self.n_l1), ("l2", self.n_l2), ("pfc", self.n_l3)):
            circ = self._microcircuits.get(layer)
            if circ is None or circ.voltage.shape != (sz,):
                circ = CorticalMicrocircuit(sz, self.device, inhibitory=self._inhibitory[layer])
                circ.threshold.fill_(0.33)
                circ.voltage.copy_(0.60 * circ.threshold * torch.rand((sz,), device=self.device))
                circ.adaptation.fill_(0.10)
                self._microcircuits[layer] = circ
            if self.adlif_habituation_rate > 0.0:
                hab = self._basal_habituation.get(layer)
                if hab is None or hab.shape != (sz,) or hab.device != self.device:
                    self._basal_habituation[layer] = torch.zeros((sz,), device=self.device, dtype=torch.float32)

    @staticmethod
    def _norm_pe_gpu(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU normalized prediction error in [0, 1] matching _norm_pe exactly."""
        t_norm = target.norm()
        p_norm = pred.norm()
        cos = (target * pred).sum() / (t_norm * p_norm).clamp_min(1e-12)
        pe = (0.5 * (1.0 - cos)).clamp(0.0, 1.0)
        pe = torch.where(p_norm < 1e-6, torch.full_like(pe, 0.85), pe)
        return torch.where(t_norm < 1e-6, torch.zeros_like(pe), pe)

    @torch.no_grad()
    def _run_cortical_forward_block(
        self,
        x: torch.Tensor,
        theta_t: torch.Tensor,
        gamma_t: torch.Tensor,
        run_l2: bool,
        run_pfc: bool,
        gain: float | torch.Tensor,
        noise_l1: torch.Tensor | None = None,
        noise_l2: torch.Tensor | None = None,
        noise_pfc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-GPU static-shape cortical forward + AdLIF pass (safe for CUDA Graph capture!)."""
        in_graph = torch.cuda.is_current_stream_capturing() if self.device.type == "cuda" else False
        pred_l2 = F.normalize(
            self._cortical_projection(self.G_32, self.state_l3, "pfc", matrix_name="G_32", dense_source=in_graph),
            dim=-1, eps=1e-6,
        )
        pred_l1 = F.normalize(
            self._cortical_projection(self.G_21, self.state_l2, "l2", matrix_name="G_21", dense_source=in_graph),
            dim=-1, eps=1e-6,
        )
        pred_x = F.normalize(
            self._cortical_projection(self.G_10, self.state_l1, "l1", dense_source=in_graph),
            dim=-1, eps=1e-6,
        )

        err_x = x - pred_x
        surprise_x_t = self._norm_pe_gpu(x, pred_x)
        err_scale = err_x.abs().mean().clamp(min=1e-4)
        sup_mask_x = torch.sigmoid(((err_x.abs() / err_scale) - 0.65) * 4.0)
        suppressed_err_x = err_x * sup_mask_x
        suppression_pct_t = (sup_mask_x < 0.45).float().mean() * 100.0

        # Layer L1 (runs every Gamma tick)
        raw_l1 = self.W_in_L1.matvec(0.55 * x + 0.45 * suppressed_err_x) * theta_t
        err_l1 = raw_l1 - 0.35 * pred_l1
        surprise_l1_t = self._norm_pe_gpu(raw_l1, pred_l1)
        if self.use_adlif:
            z_l1 = self._adlif_step("l1", raw_l1, pred_l1, gamma_t, gain=gain, noise_buf=noise_l1)
        else:
            pre_l1 = raw_l1 + 0.25 * err_l1 - self.thresh_l1 - self.fatigue_l1 + gamma_t
            z_l1, _, _ = k_wta(pre_l1.unsqueeze(0), k=_safe_k_for_size(self.n_l1), normalize=True)
            z_l1 = z_l1.squeeze(0)

        # Layer L2
        if run_l2:
            input_l2 = z_l1 - pred_l1 if self.use_adlif else z_l1
            raw_l2 = self._cortical_projection(
                self.W_12, input_l2, "l1", matrix_name="W_12", dense_source=self.use_adlif or in_graph
            ) * theta_t
            err_l2 = raw_l2 - 0.35 * pred_l2
            surprise_l2_t = self._norm_pe_gpu(raw_l2, pred_l2)
            if self.use_adlif:
                z_l2 = self._adlif_step("l2", raw_l2, pred_l2, gamma_t, gain=gain, noise_buf=noise_l2)
            else:
                pre_l2 = raw_l2 + 0.25 * err_l2 - self.thresh_l2 - self.fatigue_l2 + gamma_t
                z_l2, _, _ = k_wta(pre_l2.unsqueeze(0), k=_safe_k_for_size(self.n_l2), normalize=True)
                z_l2 = z_l2.squeeze(0)
        else:
            z_l2 = self.state_l2
            surprise_l2_t = torch.zeros((), device=self.device, dtype=torch.float32)

        # Layer L3 (PFC)
        if run_pfc:
            input_pfc = z_l2 - pred_l2 if self.use_adlif else z_l2
            raw_l3 = self._cortical_projection(
                self.W_23, input_pfc, "l2", matrix_name="W_23", dense_source=self.use_adlif or in_graph
            ) * theta_t
            if self.use_adlif:
                apical_pfc = F.interpolate(
                    self.pfc_feedback.view(1, 1, -1),
                    size=self.n_l3,
                    mode="linear",
                    align_corners=False,
                ).flatten().mul_(math.sqrt(self.sensory_dim))
                z_l3 = self._adlif_step("pfc", raw_l3, apical_pfc, gamma_t, gain=gain, noise_buf=noise_pfc)
                self.pfc_feedback.mul_(0.98)
            else:
                pre_l3 = raw_l3 - self.thresh_l3 - self.fatigue_l3 + gamma_t
                z_l3, _, _ = k_wta(pre_l3.unsqueeze(0), k=_safe_k_for_size(self.n_l3), normalize=True)
                z_l3 = z_l3.squeeze(0)
        else:
            z_l3 = self.state_l3

        return z_l1, z_l2, z_l3, pred_l1, pred_l2, err_x, surprise_x_t, surprise_l1_t, surprise_l2_t, suppression_pct_t

    @torch.no_grad()
    def _run_cortical_graph_or_eager(
        self,
        mode: str,
        x: torch.Tensor,
        theta_gate: float,
        gamma_mod: float,
        run_l2: bool,
        run_pfc: bool,
        allow_capture: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gain = self.neuromod.cortical_gain
        can_graph = (
            self.device.type == "cuda"
            and self.use_adlif
            and self.use_cuda_graphs
            and (not is_cuda_training_active())
        )
        if not can_graph:
            theta_t = torch.tensor(theta_gate, device=self.device, dtype=torch.float32)
            gamma_t = torch.tensor(gamma_mod, device=self.device, dtype=torch.float32)
            return self._run_cortical_forward_block(x, theta_t, gamma_t, run_l2, run_pfc, gain)

        # Lazy CUDA Graph capture: never allocate/capture graphs during idle spontaneous ticks
        g = self._cortical_cuda_graphs.get(mode)
        if g is None and not allow_capture:
            theta_t = torch.tensor(theta_gate, device=self.device, dtype=torch.float32)
            gamma_t = torch.tensor(gamma_mod, device=self.device, dtype=torch.float32)
            return self._run_cortical_forward_block(x, theta_t, gamma_t, run_l2, run_pfc, gain)

        # Static GPU I/O + external RNG noise buffers (ZERO Philox RNG inside CUDA Graph capture!)
        if not self._cg_bufs:
            self._ensure_adlif_microcircuits()
            self._cg_bufs = {
                "x": torch.zeros((self.sensory_dim,), device=self.device, dtype=torch.float32),
                "theta": torch.ones((), device=self.device, dtype=torch.float32),
                "gamma": torch.zeros((), device=self.device, dtype=torch.float32),
                "gain": torch.ones((), device=self.device, dtype=torch.float32),
                "noise_l1": torch.zeros((self.n_l1,), device=self.device, dtype=torch.float32),
                "noise_l2": torch.zeros((self.n_l2,), device=self.device, dtype=torch.float32),
                "noise_pfc": torch.zeros((self.n_l3,), device=self.device, dtype=torch.float32),
                "z_l1": torch.zeros((self.n_l1,), device=self.device, dtype=torch.float32),
                "z_l2": torch.zeros((self.n_l2,), device=self.device, dtype=torch.float32),
                "z_l3": torch.zeros((self.n_l3,), device=self.device, dtype=torch.float32),
                "pred_l1": torch.zeros((self.n_l1,), device=self.device, dtype=torch.float32),
                "pred_l2": torch.zeros((self.n_l2,), device=self.device, dtype=torch.float32),
                "err_x": torch.zeros((self.sensory_dim,), device=self.device, dtype=torch.float32),
                "sx": torch.zeros((), device=self.device, dtype=torch.float32),
                "sl1": torch.zeros((), device=self.device, dtype=torch.float32),
                "sl2": torch.zeros((), device=self.device, dtype=torch.float32),
                "sup": torch.zeros((), device=self.device, dtype=torch.float32),
            }

        buf = self._cg_bufs
        buf["x"].copy_(x)
        buf["theta"].fill_(theta_gate)
        buf["gamma"].fill_(gamma_mod)
        buf["gain"].fill_(gain)
        if self.adlif_noise_std > 0.0:
            buf["noise_l1"].normal_()
            if run_l2:
                buf["noise_l2"].normal_()
            if run_pfc:
                buf["noise_pfc"].normal_()

        if g is None:
            if CUDA_GRAPH_CAPTURE_LOCK.acquire(blocking=False):
                try:
                    if not is_cuda_training_active():
                        s = torch.cuda.Stream(device=self.device)
                        s.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(s):
                            out_w = self._run_cortical_forward_block(
                                buf["x"], buf["theta"], buf["gamma"], run_l2, run_pfc, buf["gain"],
                                noise_l1=buf["noise_l1"], noise_l2=buf["noise_l2"], noise_pfc=buf["noise_pfc"],
                            )
                            buf["z_l1"].copy_(out_w[0]); buf["z_l2"].copy_(out_w[1]); buf["z_l3"].copy_(out_w[2])
                            buf["pred_l1"].copy_(out_w[3]); buf["pred_l2"].copy_(out_w[4]); buf["err_x"].copy_(out_w[5])
                            buf["sx"].copy_(out_w[6]); buf["sl1"].copy_(out_w[7]); buf["sl2"].copy_(out_w[8]); buf["sup"].copy_(out_w[9])
                        torch.cuda.current_stream(self.device).wait_stream(s)
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg, stream=s, capture_error_mode="thread_local"):
                            out_c = self._run_cortical_forward_block(
                                buf["x"], buf["theta"], buf["gamma"], run_l2, run_pfc, buf["gain"],
                                noise_l1=buf["noise_l1"], noise_l2=buf["noise_l2"], noise_pfc=buf["noise_pfc"],
                            )
                            buf["z_l1"].copy_(out_c[0]); buf["z_l2"].copy_(out_c[1]); buf["z_l3"].copy_(out_c[2])
                            buf["pred_l1"].copy_(out_c[3]); buf["pred_l2"].copy_(out_c[4]); buf["err_x"].copy_(out_c[5])
                            buf["sx"].copy_(out_c[6]); buf["sl1"].copy_(out_c[7]); buf["sl2"].copy_(out_c[8]); buf["sup"].copy_(out_c[9])
                        torch.cuda.current_stream(self.device).wait_stream(s)
                        self._cortical_cuda_graphs[mode] = cg
                        # Warmup `out_w` already computed and wrote this tick's outputs into `buf` (do not double-step!).
                        return (
                            buf["z_l1"], buf["z_l2"], buf["z_l3"],
                            buf["pred_l1"], buf["pred_l2"], buf["err_x"],
                            buf["sx"], buf["sl1"], buf["sl2"], buf["sup"],
                        )
                except Exception:
                    self._cortical_cuda_graphs[mode] = None
                finally:
                    CUDA_GRAPH_CAPTURE_LOCK.release()
            return self._run_cortical_forward_block(
                buf["x"], buf["theta"], buf["gamma"], run_l2, run_pfc, buf["gain"],
                noise_l1=buf["noise_l1"], noise_l2=buf["noise_l2"], noise_pfc=buf["noise_pfc"],
            )

        g.replay()
        return (
            buf["z_l1"], buf["z_l2"], buf["z_l3"],
            buf["pred_l1"], buf["pred_l2"], buf["err_x"],
            buf["sx"], buf["sl1"], buf["sl2"], buf["sup"],
        )

    def _adlif_step(
        self,
        layer: str,
        basal: torch.Tensor,
        apical: torch.Tensor,
        oscillation: float | torch.Tensor,
        gain: float | torch.Tensor | None = None,
        noise_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        basal = torch.nan_to_num(basal, nan=0.0, posinf=2.0, neginf=-2.0)
        apical = torch.nan_to_num(apical, nan=0.0, posinf=2.0, neginf=-2.0)
        if self.use_dale_projections:
            basal = basal - basal.mean()
        if self.adlif_habituation_rate > 0.0:
            habituated = self._basal_habituation.get(layer)
            if habituated is None or habituated.shape != basal.shape or habituated.device != basal.device:
                habituated = torch.zeros_like(basal)
                self._basal_habituation[layer] = habituated
            signal = basal - habituated
            habituated.lerp_(basal, self.adlif_habituation_rate)
            basal = signal
        scale = basal.square().mean().sqrt().clamp_min(0.025)
        signal_gain = self.adlif_signal_gain
        if signal_gain is None:
            signal_gain = 0.04 if self.use_dale_projections else 0.08
        drive = 0.20 + signal_gain * basal / scale
        circuit = self._microcircuits.get(layer)
        if circuit is None or circuit.voltage.shape != basal.shape:
            circuit = CorticalMicrocircuit(
                basal.numel(), basal.device, inhibitory=self._inhibitory[layer]
            )
            circuit.threshold.copy_((1.25 * drive + 0.08).clamp_min(0.12))
            circuit.voltage.copy_(0.60 * circuit.threshold * torch.rand_like(basal))
            circuit.adaptation.fill_(0.10)
            self._microcircuits[layer] = circuit
        background = (
            self.adlif_noise_std * noise_buf
            if (noise_buf is not None and noise_buf.shape == basal.shape)
            else self.adlif_noise_std * torch.randn_like(basal)
        )
        total_basal = drive + 0.05 * oscillation + background
        if isinstance(gain, torch.Tensor):
            # Scale basal directly on GPU so dynamic NE gain works inside captured CUDA Graphs!
            return circuit(total_basal * gain, apical, gain=1.0)
        eff_gain = self.neuromod.cortical_gain if gain is None else float(gain)
        return circuit(total_basal, apical, gain=eff_gain)

    @torch.no_grad()
    def cognitive_step(
        self,
        sensory_vec: torch.Tensor | None = None,
        external_valence: float = 0.0,
        allow_growth: bool = True,
        spontaneous: bool = False,
        pinned: bool = False,
        ca1_novelty: float | None = None,
        sleep_phase: str | None = None,
    ) -> LivingStepTelemetry:
        """
        Execute one full local-plasticity Living Brain cycle (ZERO backprop!):
          1. Theta/Gamma clock tick + short-term firing-rate fatigue recovery.
          2. Hierarchical Predictive Coding (L3 -> L2 -> L1) + Predictive Suppression.
          3. M4 Basal Ganglia Intrinsic Curiosity (Goldilocks uncertainty + learning progress)
             + Boredom-triggered epistemic exploration of under-explored memory regions.
          4. 4-Channel NeuromodulatorBus update (NE, DA, ACh, 5-HT).
          5. 3-Factor Oja-Hebb local synaptic plasticity via SparseEligibilityTracePool + CUDA kernel.
          6. Structural Neurogenesis if surprise persists / layers saturate (within memory budget).
        """
        t_step_start = time.perf_counter()
        with self.lock:
            self.tick_count += 1
            # Nested Theta (~6 Hz) and Gamma (~40 Hz) oscillators
            self.theta_phase = (self.theta_phase + 0.35) % (2.0 * math.pi)
            self.gamma_phase = (self.gamma_phase + 2.30) % (2.0 * math.pi)
            theta_gate = 0.85 + 0.15 * math.sin(self.theta_phase)
            gamma_mod = 0.04 * math.sin(self.gamma_phase)

            x = self._project_sensory(sensory_vec)

            # Pillar 6: Error-Gated Multi-Rate Clock selects mode BEFORE cortical pass (zero mid-step GPU sync!)
            if self.use_error_gated_clock:
                clock_mode = self.error_clock.select_mode(
                    l1_error_norm=self._last_surprise_l1,
                    ca1_novelty=float(ca1_novelty or 0.0),
                    ne_level=self.neuromod.noradrenaline,
                )
                run_l2 = clock_mode in ("Graph_L1_L2", "Graph_Full")
                run_pfc = clock_mode == "Graph_Full"
                self.last_clock_mode = clock_mode
            else:
                clock_mode = "Graph_Full"
                run_l2 = True
                run_pfc = True
                self.last_clock_mode = "Graph_Full"

            # Execute L1 -> L2 -> PFC via captured CUDA Graph slot or eager zero-sync GPU path
            (
                z_l1, z_l2, z_l3,
                pred_l1, pred_l2, err_x,
                surprise_x_t, surprise_l1_t, surprise_l2_t, suppression_pct_t,
            ) = self._run_cortical_graph_or_eager(
                clock_mode, x, theta_gate, gamma_mod, run_l2, run_pfc, allow_capture=(not spontaneous)
            )

            # Associative Hub (M1_assoc) integrating L3 + recurrent W_assoc_rec + M2 recall when ACh is low
            h_rec = self.W_assoc_rec.matvec(self.state_assoc)
            m2_recall_drive = torch.zeros_like(self.state_assoc)
            w3a_drive = self._cortical_projection(self.W_3a, z_l3, "pfc")
            top_m2_t: torch.Tensor | None = None
            if self.m2_assoc_traces.shape[0] > 0 and self.neuromod.acetylcholine < 0.75:
                q_a = F.normalize(w3a_drive, dim=-1, eps=1e-6)
                sims = self.m2_assoc_traces.float() @ q_a
                attn = F.softmax(10.0 * sims, dim=0)
                m2_recall_drive = F.normalize(attn @ self.m2_assoc_traces.float(), dim=-1, eps=1e-6)
                top_m2_t = torch.argmax(sims)

            pre_assoc = (
                0.70 * w3a_drive
                + 0.20 * h_rec
                + (1.0 - self.neuromod.acetylcholine) * 0.22 * m2_recall_drive
                - self.thresh_assoc
                - self.fatigue_assoc
            )
            z_assoc, _, _ = k_wta(pre_assoc.unsqueeze(0), k=_safe_k_for_size(self.n_assoc), normalize=True)
            z_assoc = z_assoc.squeeze(0)

            # ── Pillar 3: M4 Basal Ganglia — Compute GPU scalars for SINGLE batched read! ──
            m4_sims = self.m4_prototypes.matvec(z_assoc)
            best_m4_idx_t = torch.argmax(m4_sims)
            best_m4_sim_t = m4_sims[best_m4_idx_t]
            prev_unit_err_t = self.m4_err_ema[best_m4_idx_t]

            # ── Pillar 5: Firing-Rate Fatigue & Long-Term Threshold Homeostasis ──
            # Fix ErrorGatedClock bug: skipped layers ONLY decay fatigue (never double-charge frozen state!).
            fat_decay = 0.80 if spontaneous else 0.84
            fat_add = 0.12 if spontaneous else 0.20
            for st_name, z_new, fat_name, thr_name, avg_name, did_run in (
                ("state_l1", z_l1, "fatigue_l1", "thresh_l1", "avg_act_l1", True),
                ("state_l2", z_l2, "fatigue_l2", "thresh_l2", "avg_act_l2", run_l2),
                ("state_l3", z_l3, "fatigue_l3", "thresh_l3", "avg_act_l3", run_pfc),
                ("state_assoc", z_assoc, "fatigue_assoc", "thresh_assoc", "avg_act_assoc", True),
            ):
                fat = getattr(self, fat_name)
                if not did_run:
                    fat.mul_(fat_decay)
                    continue
                if self._cg_bufs and (z_new is self._cg_bufs.get(st_name.replace("state_", "z_"))):
                    getattr(self, st_name).copy_(z_new)
                else:
                    setattr(self, st_name, z_new)
                fired = (z_new > 0).float()
                fat.mul_(fat_decay).add_(fat_add * fired)
                fat.clamp_(0.0, 1.2)
                avg = getattr(self, avg_name)
                avg.mul_(0.95).add_(0.05 * fired)
                thr = getattr(self, thr_name)
                thr.add_(0.010 * (avg - 0.04))
                thr.clamp_(-0.15, 0.15)

            mean_fat_t = (
                self.fatigue_l1.mean() + self.fatigue_l2.mean() + self.fatigue_l3.mean() + self.fatigue_assoc.mean()
            ) * 0.25
            sat_frac_t = (self.avg_act_assoc > 0.075).float().mean()

            # SINGLE batched GPU->CPU transfer per tick (or every 4 ticks when spontaneous=True!)
            do_read = (not spontaneous) or (self.tick_count % 4 == 0) or (self.device.type == "cpu")
            if do_read:
                pack = torch.stack([
                    surprise_x_t,
                    surprise_l1_t,
                    surprise_l2_t,
                    suppression_pct_t,
                    best_m4_idx_t.float(),
                    best_m4_sim_t,
                    prev_unit_err_t,
                    mean_fat_t,
                    sat_frac_t,
                    top_m2_t.float() if top_m2_t is not None else torch.full((), -1.0, device=self.device),
                ])
                vals = pack.cpu().tolist()
                self._cached_scalars = vals
            else:
                vals = self._cached_scalars

            surprise_x = float(vals[0])
            surprise_l1 = float(vals[1])
            surprise_l2 = float(vals[2])
            suppression_pct = float(vals[3])
            best_m4_idx = int(vals[4])
            best_m4_sim = float(vals[5])
            prev_unit_err = float(vals[6])
            mean_fatigue = float(vals[7])
            saturated = float(vals[8]) > 0.25
            if len(vals) > 9 and int(vals[9]) >= 0 and int(vals[9]) < self.m2_last_used.shape[0]:
                self.m2_last_used[int(vals[9])] = self.tick_count
            self._last_surprise_l1 = surprise_l1

            total_surprise = float(0.45 * surprise_x + 0.30 * surprise_l1 + 0.25 * surprise_l2)
            learning_progress = max(0.0, self.prev_surprise - total_surprise)
            self.prev_surprise = total_surprise

            m4_novelty = max(0.0, min(1.0, 1.0 - min(1.0, max(0.0, best_m4_sim) * 2.2)))
            uncertainty = max(0.0, min(1.0, 0.45 * m4_novelty + 0.55 * total_surprise))
            unit_lp = max(0.0, prev_unit_err - total_surprise)
            self.m4_err_ema[best_m4_idx] = 0.85 * prev_unit_err + 0.15 * total_surprise
            self.m4_visits[best_m4_idx] += 1.0

            goldilocks = math.exp(-(((uncertainty - 0.45) / 0.28) ** 2))
            cur_raw = float(goldilocks * (0.48 + 2.4 * (learning_progress + unit_lp)))
            if spontaneous:
                cur_raw *= 0.65
            intrinsic_curiosity = max(0.0, min(1.0, cur_raw))

            boredom_exploration = False
            if total_surprise < 0.16:
                self.low_surprise_streak += 1
            else:
                self.low_surprise_streak = 0

            if self.low_surprise_streak >= 3:
                boredom_exploration = True
                self.total_explorations += 1
                self.low_surprise_streak = 0
                least_visited = int(torch.argmin(self.m4_visits).item())
                explore_vec = self.m4_prototypes[least_visited].float()
                if self.m2_assoc_traces.shape[0] >= 2:
                    oldest_idx = int(torch.argmin(self.m2_last_used).item())
                    explore_vec = F.normalize(0.6 * explore_vec + 0.4 * self.m2_assoc_traces[oldest_idx].float(), dim=-1)
                z_assoc, _, _ = k_wta((0.55 * z_assoc + 0.45 * explore_vec).unsqueeze(0), k=_safe_k_for_size(self.n_assoc), normalize=True)
                z_assoc = z_assoc.squeeze(0)
                self.state_assoc = z_assoc

            # ── Pillar 4: 4-Channel NeuromodulatorBus (NE, DA, ACh, 5-HT) ────
            self.surprise_ema = 0.90 * self.surprise_ema + 0.10 * total_surprise
            eff_novelty = float(ca1_novelty) if ca1_novelty is not None else float(m4_novelty)
            self.neuromod.update(
                free_energy=total_surprise,
                ca1_novelty=eff_novelty,
                intrinsic_curiosity=intrinsic_curiosity,
                external_valence=external_valence,
                spontaneous=spontaneous,
                sleep_phase=sleep_phase,
            )
            if self.neuromod.should_reset_adaptation:
                self.fatigue_l1.mul_(0.35)
                self.fatigue_l2.mul_(0.35)
                self.fatigue_l3.mul_(0.35)
                self.fatigue_assoc.mul_(0.35)
                for circuit in self._microcircuits.values():
                    circuit.reset_adaptation(0.35)

            self.m4_values[best_m4_idx] = 0.85 * self.m4_values[best_m4_idx] + 0.15 * self.neuromod.dopamine

            # ── Pillar 4: 3-Factor Neuromodulated Oja-Hebb Plasticity (ZERO Backprop!)
            mod_m = self.neuromod.modulation_factor()
            lr_eff = 0.018 * (0.60 + 0.55 * self.neuromod.noradrenaline) * max(0.15, 0.70 + 0.40 * self.neuromod.dopamine)
            if spontaneous:
                lr_eff *= 0.35

            self._oja_hebb_update(self.W_in_L1, z_l1, x, lr_eff, decay=0.04)
            if run_l2:
                self._oja_hebb_update(self.W_12, z_l2, z_l1, lr_eff, decay=0.04)
            if run_pfc:
                self._oja_hebb_update(self.W_23, z_l3, z_l2, lr_eff, decay=0.04)
            self._oja_hebb_update(self.W_3a, z_assoc, z_l3, lr_eff, decay=0.04)

            self._local_predictive_update(self.G_10, err_x, z_l1, lr_eff * 1.15)
            if run_l2:
                self._local_predictive_update(self.G_21, z_l1 - pred_l1, z_l2, lr_eff * 1.10)
            if run_pfc:
                self._local_predictive_update(self.G_32, z_l2 - pred_l2, z_l3, lr_eff * 1.10)

            # Three-Factor Sparse Eligibility Trace Pool: accumulate every tick (sync-free), consolidate every 4 ticks or on high salience!
            self.elig_pool_assoc.decay(trace_gamma=0.88, tag_gamma=0.985)
            tag_boost = max(0.5, self.neuromod.dopamine + 0.5 * self.neuromod.noradrenaline)
            self.elig_pool_assoc.record_coactivation(
                z_assoc, z_assoc, alpha=0.25, max_post=24, max_pre=24, tag_boost=tag_boost, zero_diag=True
            )
            do_consolidate = (self.tick_count % 4 == 0) or (mod_m > 1.25) or (sleep_phase is not None)
            if do_consolidate:
                ThreeFactorPlasticity.consolidate_pool(
                    self.W_assoc_rec,
                    self.elig_pool_assoc,
                    modulator=mod_m,
                    lr=0.012 if not spontaneous else 0.004,
                    oja_lambda=0.04,
                    post_activity=z_assoc,
                    inhibitory_mask=None,
                    zero_diag=True,
                    clamp_max=1.0,
                )
            if self.use_adlif:
                if run_l2:
                    self.elig_pool_l12.decay(trace_gamma=0.88, tag_gamma=0.985)
                    self.elig_pool_l12.record_coactivation(z_l2, z_l1, alpha=0.20, max_post=16, max_pre=16, tag_boost=tag_boost)
                    if do_consolidate:
                        ThreeFactorPlasticity.consolidate_pool(
                            self.W_12,
                            self.elig_pool_l12,
                            modulator=mod_m,
                            lr=0.006 if not spontaneous else 0.002,
                            oja_lambda=0.04,
                            post_activity=z_l2,
                            inhibitory_mask=self._inhibitory["l1"] if self.use_dale_projections else None,
                            clamp_max=1.2,
                        )
                if run_pfc:
                    self.elig_pool_l23.decay(trace_gamma=0.88, tag_gamma=0.985)
                    self.elig_pool_l23.record_coactivation(z_l3, z_l2, alpha=0.20, max_post=16, max_pre=16, tag_boost=tag_boost)
                    if do_consolidate:
                        ThreeFactorPlasticity.consolidate_pool(
                            self.W_23,
                            self.elig_pool_l23,
                            modulator=mod_m,
                            lr=0.006 if not spontaneous else 0.002,
                            oja_lambda=0.04,
                            post_activity=z_l3,
                            inhibitory_mask=self._inhibitory["l2"] if self.use_dale_projections else None,
                            clamp_max=1.2,
                        )

            p_upd = F.normalize(
                (1.0 - 0.12) * self.m4_prototypes.dequant_row(best_m4_idx) + 0.12 * z_assoc, dim=-1, eps=1e-6
            )
            self.m4_prototypes.set_rows(
                torch.tensor([best_m4_idx], device=self.device, dtype=torch.long),
                p_upd.unsqueeze(0),
                stochastic=True,
            )

            m2_encoded = False
            if (not spontaneous) and (pinned or total_surprise >= 0.25 or self.neuromod.acetylcholine >= 0.65):
                self._encode_m2_episode(z_assoc, x, total_surprise, self.neuromod.dopamine, pinned=bool(pinned))
                m2_encoded = True

            # ── Pillar 1 & 6: Structural Neurogenesis Trigger ────────────────
            if total_surprise >= 0.38 or uncertainty >= 0.62:
                self.high_surprise_streak += 1
            else:
                self.high_surprise_streak = max(0, self.high_surprise_streak - 1)

            neurons_added = 0
            ng_events = 0
            if allow_growth and (self.high_surprise_streak >= 3 or saturated):
                self.high_surprise_streak = 0
                neurons_added = self.grow_structure(
                    add_l1=128, add_l2=96, add_l3=64, add_assoc=96, add_m4=32, seed_input=x
                )
                if neurons_added > 0:
                    ng_events = 1

            if neurons_added > 0 or (self.tick_count % 32 == 0):
                budget_res = self.enforce_memory_budget()
            else:
                budget_res = {"pruned_synapses": 0, "pruned_episodes": 0, "pruned_neurons": 0}

            tel = LivingStepTelemetry(
                surprise=total_surprise,
                surprise_l1=surprise_l1,
                surprise_l2=surprise_l2,
                surprise_l3=surprise_x,
                predictive_suppression_pct=suppression_pct,
                intrinsic_curiosity=intrinsic_curiosity,
                learning_progress=learning_progress,
                boredom_exploration=boredom_exploration,
                neurogenesis_events=ng_events,
                neurons_added=neurons_added,
                pruned_synapses=budget_res["pruned_synapses"],
                pruned_episodes=budget_res["pruned_episodes"],
                m2_encoded=m2_encoded,
                theta_phase=self.theta_phase,
                gamma_phase=self.gamma_phase,
                mean_fatigue=mean_fatigue,
                neuromodulators=self.neuromod.to_dict(),
            )
            if sleep_phase is None:
                # Realistic homeostatic sleep pressure: slow drift at idle, gradual rise during active wake
                pressure_inc = (0.0028 if not spontaneous else 0.00015) + (0.0042 if m2_encoded else 0.0)
                self.sleep_pressure = min(1.0, self.sleep_pressure + pressure_inc)

            self.last_step_ms = round((time.perf_counter() - t_step_start) * 1000.0, 3)
            self.last_telemetry = tel
            return tel

    @torch.no_grad()
    def _oja_hebb_update(
        self,
        W: QuantizedSynapseMatrix | torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        lr: float,
        decay: float = 0.04,
        zero_diag: bool = False,
    ) -> None:
        """
        Sparse Oja-Hebb local rule (ONLY updates active postsynaptic rows y > 0 -> ultra fast!):
            dW_i = lr * y_i * (x - decay * y_i * W_i)
        """
        if isinstance(W, (QuantizedSynapseMatrix, SWBSRSynapseMatrix)):
            W.oja_hebb_update(y, x, lr=lr, decay=decay, max_row_norm=1.2, zero_diag=zero_diag)
            return
        active = torch.nonzero(y > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return
        y_a = y[active].unsqueeze(1)  # [k, 1]
        w_sub = W.index_select(0, active).float()  # [k, in_dim]
        dw = lr * y_a * (x.unsqueeze(0) - decay * y_a * w_sub)
        w_new = w_sub + dw
        norms = w_new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        w_new = w_new * torch.clamp(1.2 / norms, max=1.0)
        W[active] = w_new.to(dtype=W.dtype)

    @torch.no_grad()
    def strengthen_association_oja(
        self,
        vec_a: torch.Tensor,
        vec_c: torch.Tensor,
        lr: float = 0.015,
        thought_vec: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Gently strengthen bidirectional A <-> C associative links in M1 `W_assoc_rec` (FP8)
        using local Oja-Hebb plasticity (zero backprop) when a 2-hop DMN/REM insight is accepted.
        """
        with self.lock:
            def _to_assoc_sdr(v: torch.Tensor) -> torch.Tensor:
                x0 = self._project_sensory(v)
                h1 = F.relu(self.W_in_L1.matvec(x0))
                s1, _, _ = k_wta(h1, k=_safe_k_for_size(self.n_l1, 0.05), normalize=True)
                h2 = F.relu(self._cortical_projection(self.W_12, s1, "l1", matrix_name="W_12"))
                s2, _, _ = k_wta(h2, k=_safe_k_for_size(self.n_l2, 0.05), normalize=True)
                h3 = F.relu(self._cortical_projection(self.W_23, s2, "l2", matrix_name="W_23"))
                s3, _, _ = k_wta(h3, k=_safe_k_for_size(self.n_l3, 0.05), normalize=True)
                ha = F.relu(self._cortical_projection(self.W_3a, s3, "pfc"))
                sa, _, _ = k_wta(ha, k=_safe_k_for_size(self.n_assoc, 0.06), normalize=True)
                return sa

            assoc_a = _to_assoc_sdr(vec_a)
            assoc_c = _to_assoc_sdr(vec_c)
            eff_lr = max(1e-4, min(0.08, float(lr)))
            self._oja_hebb_update(self.W_assoc_rec, assoc_a, assoc_c, lr=eff_lr, decay=0.04, zero_diag=True)
            self._oja_hebb_update(self.W_assoc_rec, assoc_c, assoc_a, lr=eff_lr, decay=0.04, zero_diag=True)
            self.W_assoc_rec.fill_diagonal_(0.0)
            delta_norm = float(eff_lr * (assoc_a.norm().item() * assoc_c.norm().item()))

            if thought_vec is not None:
                s_th = self._project_sensory(thought_vec)
                a_th = _to_assoc_sdr(thought_vec)
                self._encode_m2_episode(a_th, s_th, surprise=0.30, valence=0.35, pinned=False)

            return {
                "delta_norm": round(delta_norm, 6),
                "assoc_cos_ac": round(
                    float(F.cosine_similarity(assoc_a.unsqueeze(0), assoc_c.unsqueeze(0)).item()),
                    4,
                ),
            }

    @torch.no_grad()
    def _local_predictive_update(
        self,
        G: QuantizedSynapseMatrix | torch.Tensor,
        err: torch.Tensor,
        src_sdr: torch.Tensor,
        lr: float,
    ) -> None:
        """Local Predictive Coding update on top-down generative weights G (ONLY active presynaptic cols!)."""
        if isinstance(G, (QuantizedSynapseMatrix, SWBSRSynapseMatrix)):
            G.local_predictive_update(err, src_sdr, lr=lr, max_col_norm=1.2)
            return
        active = torch.nonzero(src_sdr > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return
        g_sub = G.index_select(1, active).float()  # [out_dim, k]
        dg = lr * torch.outer(err, src_sdr[active])
        g_new = g_sub + dg
        norms = g_new.norm(dim=0, keepdim=True).clamp(min=1e-6)
        g_new = g_new * torch.clamp(1.2 / norms, max=1.0)
        G[:, active] = g_new.to(dtype=G.dtype)

    @torch.no_grad()
    def _encode_m2_episode(
        self,
        assoc_sdr: torch.Tensor,
        sensory_vec: torch.Tensor,
        surprise: float,
        valence: float,
        pinned: bool = False,
    ) -> None:
        a_row = F.normalize(assoc_sdr.float(), dim=-1, eps=1e-6).to(dtype=self.dtype).unsqueeze(0)
        s_row = F.normalize(sensory_vec.float(), dim=-1, eps=1e-6).to(dtype=self.dtype).unsqueeze(0)
        # Merge if nearly identical to an existing M2 episode (> 0.94 cosine)
        if self.m2_assoc_traces.shape[0] > 0:
            sims = self.m2_assoc_traces.float() @ a_row.float().squeeze(0)
            max_sim, idx = torch.max(sims, dim=0)
            if float(max_sim.item()) >= 0.94:
                i = int(idx.item())
                self.m2_strengths[i] = min(5.0, float(self.m2_strengths[i].item()) + (0.60 if pinned else 0.25))
                self.m2_last_used[i] = self.tick_count
                if pinned:
                    self.m2_pinned[i] = True
                return

        self.m2_assoc_traces = torch.cat([self.m2_assoc_traces, a_row], dim=0)
        self.m2_sensory_traces = torch.cat([self.m2_sensory_traces, s_row], dim=0)
        init_strength = (2.5 + surprise) if pinned else (1.0 + surprise)
        self.m2_strengths = torch.cat([self.m2_strengths, torch.tensor([init_strength], device=self.device)], dim=0)
        self.m2_surprises = torch.cat([self.m2_surprises, torch.tensor([surprise], device=self.device)], dim=0)
        self.m2_last_used = torch.cat([self.m2_last_used, torch.tensor([self.tick_count], device=self.device, dtype=torch.int64)], dim=0)
        self.m2_valences = torch.cat([self.m2_valences, torch.tensor([valence], device=self.device)], dim=0)
        self.m2_pinned = torch.cat([self.m2_pinned, torch.tensor([bool(pinned)], device=self.device, dtype=torch.bool)], dim=0)

    # ── Sleep Offline Replay (M2 -> M1) + SHY Homeostasis (Pillar 1 & 4) ─────
    @torch.no_grad()
    def encode_external_engrams(
        self,
        sensory_vecs: torch.Tensor,
        importances: list[float] | None = None,
        pinned_flags: list[bool] | None = None,
    ) -> int:
        """
        Hippocampus -> LivingBrain (M2) NREM synchronization:
        Absorb consolidated/pinned Hippocampus engrams into M1/M2 so LivingBrainEngine
        shares the same semantic knowledge base instead of living as a separate silo.
        """
        n = int(sensory_vecs.shape[0]) if sensory_vecs.ndim >= 2 else (1 if sensory_vecs.numel() > 0 else 0)
        if n == 0:
            return 0
        vecs = sensory_vecs.unsqueeze(0) if sensory_vecs.ndim == 1 else sensory_vecs
        encoded = 0
        for i in range(n):
            imp = float(importances[i]) if (importances and i < len(importances)) else 3.5
            is_pin = bool(pinned_flags[i]) if (pinned_flags and i < len(pinned_flags)) else (imp >= 4.0)
            val = max(0.15, min(0.85, 0.15 * imp))
            tel = self.cognitive_step(
                sensory_vec=vecs[i],
                external_valence=val,
                allow_growth=False,
                spontaneous=False,
                pinned=is_pin,
            )
            if tel.m2_encoded:
                encoded += 1
        return encoded

    @torch.no_grad()
    def export_top_m2_assoc_vectors(self, top_k: int = 8) -> tuple[torch.Tensor, list[bool]]:
        """
        LivingBrain (M2) -> Cortex/Hippocampus NREM synchronization:
        Export top-k strongest / pinned M2 associative traces for cortical consolidation.
        """
        with self.lock:
            m = int(self.m2_assoc_traces.shape[0])
            if m == 0 or top_k <= 0:
                return torch.empty((0, self.n_assoc), device=self.device, dtype=torch.float32), []
            k = min(int(top_k), m)
            priority = self.m2_strengths + 0.6 * self.m2_surprises + 0.3 * self.m2_valences + self.m2_pinned.float() * 3.0
            top_idx = torch.topk(priority, k=k, largest=True, sorted=True).indices
            vecs = self.m2_assoc_traces.index_select(0, top_idx).detach().float().clone()
            pins = [bool(x) for x in self.m2_pinned.index_select(0, top_idx).detach().cpu().tolist()]
            return vecs, pins

    @torch.no_grad()
    def sleep_consolidate_replay(self, replay_steps: int = 12) -> dict[str, Any]:
        """
        Offline Sleep Consolidation (low ACh):
          - Replays high-surprise, high-valence & pinned episodes from M2 (Hippocampus) back into M1 (L1/L2/L3/Assoc)
          - Applies Synaptic Homeostasis (SHY) pruning to clear weak synaptic noise
          - Enforces memory budget cleanly while preserving all `m2_pinned` core traces
        """
        with self.lock:
            self.neuromod.acetylcholine = 0.15  # Low ACh = offline consolidation mode!
            self.neuromod.noradrenaline = 0.20
            m = int(self.m2_sensory_traces.shape[0])
            replayed = 0
            if m > 0:
                n_rep = min(m, max(1, int(replay_steps)))
                priority = self.m2_strengths + 0.8 * self.m2_surprises + 0.4 * self.m2_valences + self.m2_pinned.float() * 3.0
                top_idx = torch.topk(priority, k=n_rep, largest=True, sorted=False).indices.tolist()
                for idx in top_idx:
                    s_vec = self.m2_sensory_traces[idx].float()
                    self.cognitive_step(
                        sensory_vec=s_vec,
                        external_valence=0.35,
                        allow_growth=False,
                        spontaneous=True,
                        sleep_phase="NREM",
                    )
                    replayed += 1
                # Gentle biological forgetting curve on unpinned M2 traces (pinned traces NEVER decay)
                self.m2_strengths = torch.where(self.m2_pinned, self.m2_strengths, self.m2_strengths * 0.95)
                self.total_replay_cycles += 1

            # Synaptic Tagging & Capture during NREM SWR before SHY pruning
            ThreeFactorPlasticity.consolidate_pool(
                self.W_assoc_rec, self.elig_pool_assoc, modulator=0.65, lr=0.010,
                oja_lambda=0.02, zero_diag=True, use_tags=True, clamp_max=1.0,
            )

            pruned_syn = self._prune_weak_synapses(eps=0.012, downscale=0.94)
            # Structural rewiring within constant VRAM budget after SHY pruning!
            rewired_syn = 0
            rewired_syn += ThreeFactorPlasticity.rewire_after_shy(
                self.W_assoc_rec, self.elig_pool_assoc, max_rewire=256, zero_diag=True
            )
            if self.use_adlif:
                rewired_syn += ThreeFactorPlasticity.rewire_after_shy(
                    self.W_12, self.elig_pool_l12, max_rewire=128,
                    inhibitory_mask=self._inhibitory["l1"] if self.use_dale_projections else None,
                )
                rewired_syn += ThreeFactorPlasticity.rewire_after_shy(
                    self.W_23, self.elig_pool_l23, max_rewire=128,
                    inhibitory_mask=self._inhibitory["l2"] if self.use_dale_projections else None,
                )
            self.total_synapses_rewired += rewired_syn

            # Reset neuronal fatigue, AdLIF adaptation & sleep pressure after NREM!
            self.fatigue_l1.zero_()
            self.fatigue_l2.zero_()
            self.fatigue_l3.zero_()
            self.fatigue_assoc.zero_()
            for circuit in self._microcircuits.values():
                circuit.reset_sleep_state()
            self.sleep_pressure = max(0.0, min(0.08, self.sleep_pressure * 0.08))
            self._sync_int4_mirrors()
            budget_res = self.enforce_memory_budget()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return {
                "replayed_episodes": replayed,
                "pruned_synapses": pruned_syn + budget_res["pruned_synapses"],
                "rewired_synapses": rewired_syn,
                "pruned_episodes": budget_res["pruned_episodes"],
                "living_mb": self.living_memory_mb(),
            }

    # ── Pillar 5: Continuous Background Spontaneous Activity Clock ───────────
    def set_paused(self, paused: bool) -> None:
        """Pause/resume background spontaneous GPU ticks cleanly during heavy GPU training or sleep."""
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    def set_idle_callback(self, callback: Any | None) -> None:
        """Register an optional non-blocking DMN idle callback invoked on the background clock thread."""
        if callback is None:
            self._idle_callback = None
            self._idle_callback_is_weak = False
        elif hasattr(callback, "__self__") and hasattr(callback, "__func__"):
            # WeakMethod avoids a LivingBrainEngine <-> SleepingBrain reference cycle so GC frees VRAM cleanly
            self._idle_callback = weakref.WeakMethod(callback)
            self._idle_callback_is_weak = True
        else:
            self._idle_callback = callback
            self._idle_callback_is_weak = False

    @staticmethod
    def _spontaneous_clock_worker(
        engine_ref: weakref.ref,
        stop_event: threading.Event,
        interval_sec: float,
    ) -> None:
        while not stop_event.is_set():
            engine = engine_ref()
            if engine is None:
                break
            if not engine._pause_event.is_set() and not is_cuda_training_active():
                try:
                    # Non-blocking acquire so spontaneous background NEVER stalls chat, training, or CUDA Graph capture
                    if CUDA_GRAPH_CAPTURE_LOCK.acquire(blocking=False):
                        try:
                            if engine.lock.acquire(blocking=False):
                                try:
                                    if not engine._pause_event.is_set() and not is_cuda_training_active():
                                        engine.cognitive_step(sensory_vec=None, allow_growth=False, spontaneous=True)
                                finally:
                                    engine.lock.release()
                        finally:
                            CUDA_GRAPH_CAPTURE_LOCK.release()
                except Exception:
                    pass
                cb_raw = engine._idle_callback
                cb = cb_raw() if (cb_raw is not None and engine._idle_callback_is_weak) else cb_raw
                if cb is not None and not engine._pause_event.is_set() and not is_cuda_training_active():
                    try:
                        cb()
                    except Exception:
                        pass
                del cb, cb_raw
            del engine
            stop_event.wait(interval_sec)

    def start_spontaneous_clock(self, interval_sec: float = 0.65) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._stop_event.clear()
        self._bg_thread = threading.Thread(
            target=LivingBrainEngine._spontaneous_clock_worker,
            args=(weakref.ref(self), self._stop_event, float(interval_sec)),
            daemon=True,
            name="LivingBrainClock",
        )
        self._bg_thread.start()

    def stop_spontaneous_clock(self) -> None:
        self._stop_event.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=1.5)

    def reset(self) -> None:
        with self.lock:
            self.n_l1, self.n_l2, self.n_l3 = self._initial_cortical_sizes
            self.n_assoc = 384
            self.n_m4 = 64
            self.tick_count = 0
            self.high_surprise_streak = 0
            self.low_surprise_streak = 0
            self.total_neurogenesis_events = 0
            self.total_neurons_born = 0
            self.total_neurons_pruned = 0
            self.total_synapses_pruned = 0
            self.total_episodes_pruned = 0
            self.total_replay_cycles = 0
            self.total_explorations = 0
            self.total_synapses_rewired = 0
            self.sleep_pressure = 0.0
            self.neuromod = NeuromodulatorBus()
            self.basal_ganglia = ThalamoBasalLoop(device=self.device)
            self.error_clock = ErrorGatedClock(
                l2_period=4,
                pfc_period=8,
                l1_surprise_threshold=0.45,
                ca1_novelty_threshold=0.55,
                ne_spike_threshold=1.55,
            )
            self.last_clock_mode = "Graph_Full"
            self._invalidate_cuda_graphs()
            self._init_tensors()
            self.enforce_memory_budget()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            hw = self.hardware_memory_stats()
            eff_budget = self.effective_budget_mb()
            used_mb = hw["living_mb"]
            headroom_mb = round(max(0.0, eff_budget - used_mb), 2)
            util_pct = round(min(100.0, (used_mb / max(MIN_BUDGET_MB, eff_budget)) * 100.0), 1)
            return {
                "target_device": self.target_device_mode,
                "bio_synapse_dtype": self.bio_synapse_mode,
                "cuda_available": torch.cuda.is_available(),
                "memory_budget_mb": round(self.memory_budget_mb, 1),
                "effective_budget_mb": eff_budget,
                "min_budget_mb": MIN_BUDGET_MB,
                "max_budget_mb": MAX_BUDGET_MB,
                "living_mb": used_mb,
                "headroom_mb": headroom_mb,
                "utilization_pct": util_pct,
                "budget_status": self.budget_status,
                "gpu_allocated_mb": hw["gpu_allocated_mb"],
                "gpu_total_mb": hw["gpu_total_mb"],
                "ram_rss_mb": hw["ram_rss_mb"],
                "ram_total_mb": hw["ram_total_mb"],
                "neurons": {
                    "l1": self.n_l1,
                    "l2": self.n_l2,
                    "l3": self.n_l3,
                    "assoc": self.n_assoc,
                    "m4": self.n_m4,
                    "total": self.total_neurons_count(),
                },
                "active_synapses": self.active_synapses_count(),
                "m2_episodes": int(self.m2_assoc_traces.shape[0]),
                "m2_pinned_episodes": int(self.m2_pinned.sum().item()),
                "tick_count": self.tick_count,
                "total_neurogenesis_events": self.total_neurogenesis_events,
                "total_neurons_born": self.total_neurons_born,
                "total_neurons_pruned": self.total_neurons_pruned,
                "total_synapses_pruned": self.total_synapses_pruned,
                "total_episodes_pruned": self.total_episodes_pruned,
                "total_replay_cycles": self.total_replay_cycles,
                "total_explorations": self.total_explorations,
                "neuromodulators": self.neuromod.to_dict(),
                "use_error_gated_clock": self.use_error_gated_clock,
                "use_int4_synapses": self.use_int4_synapses,
                "synapse_storage_mode": "SWBSR+NVFP4" if self.use_int4_synapses else self.bio_synapse_mode.upper(),
                "last_clock_mode": self.last_clock_mode,
                "error_clock_counts": dict(self.error_clock.graph_counts),
                "cuda_graphs_captured": [k for k, v in self._cortical_cuda_graphs.items() if v is not None],
                "last_step": self.last_telemetry.to_dict(),
            }

    def export_state(self) -> dict[str, Any]:
        with self.lock:
            def _export_item(val: Any) -> Any:
                if isinstance(val, SWBSRSynapseMatrix):
                    return val.export_state()
                if isinstance(val, QuantizedSynapseMatrix):
                    exported = val.export_state()
                    if val.device.type == "cpu":
                        exported["data"] = exported["data"].clone()
                        if exported["row_scale"] is not None:
                            exported["row_scale"] = exported["row_scale"].clone()
                    return exported
                return val.detach().to("cpu", copy=True)

            return {
                "target_device_mode": self.target_device_mode,
                "bio_synapse_mode": self.bio_synapse_mode,
                "memory_budget_mb": self.memory_budget_mb,
                "n_l1": self.n_l1,
                "n_l2": self.n_l2,
                "n_l3": self.n_l3,
                "n_assoc": self.n_assoc,
                "n_m4": self.n_m4,
                "tick_count": self.tick_count,
                "total_neurogenesis_events": self.total_neurogenesis_events,
                "total_neurons_born": self.total_neurons_born,
                "total_neurons_pruned": self.total_neurons_pruned,
                "total_synapses_pruned": self.total_synapses_pruned,
                "total_episodes_pruned": self.total_episodes_pruned,
                "total_replay_cycles": self.total_replay_cycles,
                "total_explorations": self.total_explorations,
                "total_synapses_rewired": self.total_synapses_rewired,
                "sleep_pressure": self.sleep_pressure,
                "neuromod": {**self.neuromod.to_dict(), "serotonin_baseline": self.neuromod.serotonin_baseline},
                "basal_ganglia": self.basal_ganglia.export_state(),
                "inhibitory_populations": {
                    layer: mask.to("cpu", copy=True) for layer, mask in self._inhibitory.items()
                },
                "adlif_state": {
                    layer: {name: value.detach().to("cpu", copy=True)
                            for name, value in circuit.state_dict().items()}
                    for layer, circuit in self._microcircuits.items()
                },
                "tensors": {
                    k: _export_item(getattr(self, k))
                    for k in (
                        "W_in_L1", "G_10", "W_12", "G_21", "W_23", "G_32",
                        "W_3a", "W_assoc_rec", "E_assoc_rec",
                        "state_l1", "state_l2", "state_l3", "state_assoc", "pfc_feedback",
                        "fatigue_l1", "fatigue_l2", "fatigue_l3", "fatigue_assoc",
                        "thresh_l1", "thresh_l2", "thresh_l3", "thresh_assoc",
                        "avg_act_l1", "avg_act_l2", "avg_act_l3", "avg_act_assoc",
                        "m2_assoc_traces", "m2_sensory_traces",
                        "m2_strengths", "m2_surprises", "m2_last_used", "m2_valences", "m2_pinned",
                        "m4_prototypes", "m4_visits", "m4_err_ema", "m4_values",
                    )
                    if getattr(self, k, None) is not None
                },
            }

    @torch.no_grad()
    def import_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "tensors" not in state:
            return
        with self.lock:
            want_mode = str(state.get("target_device_mode", self.target_device_mode))
            self.target_device_mode = "gpu" if (want_mode == "gpu" and torch.cuda.is_available()) else "ram"
            self.device = torch.device("cuda" if self.target_device_mode == "gpu" else "cpu")
            self.dtype = (
                torch.bfloat16
                if (self.device.type == "cpu" or torch.cuda.is_bf16_supported())
                else torch.float16
            )
            self.bio_synapse_mode = resolve_bio_synapse_mode(self.requested_bio_synapse_dtype, self.device)
            self.memory_budget_mb = max(MIN_BUDGET_MB, min(MAX_BUDGET_MB, float(state.get("memory_budget_mb", self.memory_budget_mb))))
            self.n_l1 = int(state.get("n_l1", self.n_l1))
            self.n_l2 = int(state.get("n_l2", self.n_l2))
            self.n_l3 = int(state.get("n_l3", self.n_l3))
            self.n_assoc = int(state.get("n_assoc", self.n_assoc))
            self.n_m4 = int(state.get("n_m4", self.n_m4))
            self.tick_count = int(state.get("tick_count", 0))
            self.total_neurogenesis_events = int(state.get("total_neurogenesis_events", 0))
            self.total_neurons_born = int(state.get("total_neurons_born", 0))
            self.total_neurons_pruned = int(state.get("total_neurons_pruned", 0))
            self.total_synapses_pruned = max(0, int(state.get("total_synapses_pruned", 0)))
            self.total_episodes_pruned = int(state.get("total_episodes_pruned", 0))
            self.total_replay_cycles = int(state.get("total_replay_cycles", 0))
            self.total_explorations = int(state.get("total_explorations", 0))
            self.total_synapses_rewired = int(state.get("total_synapses_rewired", 0))
            self.sleep_pressure = float(state.get("sleep_pressure", 0.0))
            if "neuromod" in state:
                self.neuromod.load_dict(state["neuromod"])
            if "basal_ganglia" in state:
                self.basal_ganglia.import_state(state["basal_ganglia"])

            qmat_set = {
                "W_in_L1", "G_10", "W_12", "G_21", "W_23", "G_32",
                "W_3a", "W_assoc_rec", "E_assoc_rec", "m4_prototypes",
            }
            m2_mat_set = {"m2_assoc_traces", "m2_sensory_traces"}
            tensors = state["tensors"]
            if "pfc_feedback" not in tensors:
                self.pfc_feedback = torch.zeros(self.sensory_dim, device=self.device)
            for k, t in tensors.items():
                if k == "E_assoc_rec" and self.use_adlif:
                    self.E_assoc_rec = None
                    continue
                if k in qmat_set:
                    if isinstance(t, dict) and t.get("__swbsr__"):
                        sw = SWBSRSynapseMatrix.from_state(t, device=self.device)
                        if self.use_int4_synapses:
                            setattr(self, k, sw)
                        else:
                            setattr(self, k, QuantizedSynapseMatrix.from_tensor(sw.to_dense_f32(), mode=self.bio_synapse_mode, device=self.device))
                    else:
                        qm = QuantizedSynapseMatrix.from_state(t, device=self.device, mode=self.bio_synapse_mode)
                        if self.use_int4_synapses and k in ("W_12", "W_23", "G_21", "G_32", "W_assoc_rec"):
                            setattr(self, k, SWBSRSynapseMatrix.from_dense_tensor(qm.dequant_all(), block_size=16, density=self._swbsr_density, device=self.device))
                        else:
                            setattr(self, k, qm)
                elif isinstance(t, torch.Tensor):
                    if k in m2_mat_set:
                        setattr(self, k, t.to(device=self.device, dtype=self.dtype).contiguous())
                    elif k == "m2_pinned":
                        setattr(self, k, t.to(device=self.device, dtype=torch.bool).contiguous())
                    else:
                        t_clean = t.to(device=self.device).contiguous()
                        if t_clean.is_floating_point():
                            t_clean = torch.nan_to_num(t_clean, nan=0.0, posinf=1.0, neginf=0.0)
                        setattr(self, k, t_clean)
            self.W_assoc_rec.fill_diagonal_(0.0)
            self._microcircuits.clear()
            saved_masks = state.get("inhibitory_populations", {})
            saved_circuits = state.get("adlif_state", {})
            for layer, size in (("l1", self.n_l1), ("l2", self.n_l2), ("pfc", self.n_l3)):
                mask = saved_masks.get(layer)
                if isinstance(mask, torch.Tensor) and mask.shape == (size,):
                    mask = mask.to(device=self.device, dtype=torch.bool, copy=True)
                else:
                    mask = inhibitory_neurons(size, self.device)
                self._inhibitory[layer] = mask
                saved = saved_circuits.get(layer)
                if self.use_adlif and saved and saved["voltage"].numel() == size:
                    circuit = CorticalMicrocircuit(size, self.device, inhibitory=mask)
                    circuit.load_state_dict(saved)
                    circuit.sanitize_state()
                    self._microcircuits[layer] = circuit
            m2_n = int(self.m2_assoc_traces.shape[0])
            if "m2_pinned" not in tensors or int(self.m2_pinned.shape[0]) != m2_n:
                self.m2_pinned = torch.zeros((m2_n,), device=self.device, dtype=torch.bool)
            self._invalidate_cuda_graphs()
            self._sync_int4_mirrors()
            self.enforce_memory_budget()
