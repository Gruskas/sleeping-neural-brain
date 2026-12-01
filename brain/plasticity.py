"""Four-channel NeuromodulatorBus, Sparse Eligibility Trace Pool, and Three-Factor Plasticity (ZERO backprop)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .fp8_synapse import QuantizedSynapseMatrix


AGE_SEROTONIN_BASELINES: dict[str, float] = {
    "2y": 0.20,
    "5y": 0.40,
    "8y": 0.65,
    "12y": 0.80,
}


@dataclass
class NeuromodulatorBus:
    """
    4-channel global neuromodulatory bus controlling local cortical & hippocampal plasticity:
      - DA (Dopamine): Free-Energy drop / learning progress / curiosity -> consolidates e_ij & D1 Go
      - ACh (Acetylcholine): CA1 novelty + sensory salience -> high = DG/CA3 encode, low = DMN/NREM replay
      - NE (Noradrenaline): Surprise jump (delta_eps) -> gain boost, adaptation reset, plasticity spike
      - 5-HT (Serotonin): Deliberation patience in PFC <-> CA3 loop before SPEAK (matures 0.20 -> 0.80)
    """

    noradrenaline: float = 0.35   # NE  [0.10 .. 2.50]
    dopamine: float = 0.50        # DA  [-0.50 .. 2.00]
    acetylcholine: float = 0.55   # ACh [0.05 .. 0.98]
    serotonin: float = 0.40       # 5-HT [0.10 .. 0.95]
    serotonin_baseline: float = 0.40
    ca1_novelty: float = 0.0
    free_energy_ema: float = 0.35
    prev_free_energy: float = 0.35

    def set_age_stage(self, stage: str) -> None:
        key = str(stage or "5y").strip().lower()
        if key in AGE_SEROTONIN_BASELINES:
            self.serotonin_baseline = AGE_SEROTONIN_BASELINES[key]
            self.serotonin = self.serotonin_baseline

    @property
    def cortical_gain(self) -> float:
        """Phasic NE-modulated cortical gain (Aston-Jones & Cohen): 1.0 at tonic baseline, boosts on NE bursts (>1.20)."""
        return max(1.0, min(1.15, 1.0 + 0.15 * max(0.0, self.noradrenaline - 1.20)))

    @property
    def should_reset_adaptation(self) -> bool:
        return self.noradrenaline > 1.55

    @property
    def max_think_steps(self) -> int:
        """Patience in PFC <-> CA3 internal reasoning ticks driven by 5-HT."""
        if self.serotonin < 0.30:
            return 1
        if self.serotonin < 0.52:
            return 2
        if self.serotonin < 0.72:
            return 3
        return 5

    def modulation_factor(self) -> float:
        """Global third factor M(DA, ACh, NE) scaling sparse eligibility trace capture."""
        da_term = max(0.0, 0.55 + 0.55 * self.dopamine)
        ach_term = 0.50 + 0.65 * self.acetylcholine
        ne_term = 0.60 + 0.45 * self.noradrenaline
        return max(0.05, min(3.5, da_term * ach_term * ne_term))

    def update(
        self,
        *,
        free_energy: float,
        ca1_novelty: float = 0.0,
        intrinsic_curiosity: float = 0.0,
        external_valence: float = 0.0,
        spontaneous: bool = False,
        sleep_phase: str | None = None,
    ) -> dict[str, float]:
        fe = max(0.0, min(2.0, float(free_energy)))
        nov = max(0.0, min(1.0, float(ca1_novelty)))
        self.ca1_novelty = nov
        fe_drop = max(0.0, self.prev_free_energy - fe)
        fe_jump = fe - self.free_energy_ema
        self.prev_free_energy = fe
        self.free_energy_ema = 0.90 * self.free_energy_ema + 0.10 * fe

        if sleep_phase == "NREM":
            self.acetylcholine = max(0.08, 0.70 * self.acetylcholine + 0.30 * 0.15)
            self.noradrenaline = max(0.15, 0.75 * self.noradrenaline + 0.25 * 0.20)
            self.dopamine = max(0.10, min(1.50, 0.65 * self.dopamine + 0.35 * (0.55 + 1.5 * fe_drop)))
            self.serotonin = max(0.15, 0.80 * self.serotonin + 0.20 * 0.30)
            return self.to_dict()

        if sleep_phase == "REM":
            # Biological REM physiology: high ACh, very low NE & 5-HT, motor atonia
            self.acetylcholine = min(0.96, 0.60 * self.acetylcholine + 0.40 * 0.90)
            self.noradrenaline = max(0.10, 0.60 * self.noradrenaline + 0.40 * 0.12)
            self.serotonin = max(0.10, 0.60 * self.serotonin + 0.40 * 0.12)
            self.dopamine = max(0.20, min(1.60, 0.70 * self.dopamine + 0.30 * (0.65 + 0.5 * intrinsic_curiosity)))
            return self.to_dict()

        # Awake / DMN update
        if spontaneous:
            ne_target = 0.30 + 0.70 * (1.0 / (1.0 + math.exp(-6.0 * (fe_jump - 0.10))))
        else:
            nov_drive = max(0.0, max(fe, nov) - 0.32) * 1.10
            ne_target = 0.40 + 1.80 * (1.0 / (1.0 + math.exp(-6.5 * (fe_jump - 0.08)))) + nov_drive
        self.noradrenaline = max(0.15, min(2.50, 0.55 * self.noradrenaline + 0.45 * ne_target))

        da_raw = 0.38 + 1.05 * float(intrinsic_curiosity) + 1.40 * fe_drop + 0.60 * float(external_valence)
        self.dopamine = max(-0.50, min(2.00, 0.45 * self.dopamine + 0.55 * da_raw))

        if spontaneous:
            ach_target = 0.28 + 0.20 * nov
        else:
            ach_target = 0.38 + 0.56 * max(nov, 1.0 if fe > 0.22 else fe / 0.22)
        self.acetylcholine = max(0.05, min(0.98, 0.65 * self.acetylcholine + 0.35 * ach_target))

        # 5-HT tracks developmental baseline, gently reduced by acute NE urgency
        urgency_dip = max(0.0, (self.noradrenaline - 1.2) * 0.12)
        ht_target = max(0.12, min(0.95, self.serotonin_baseline - urgency_dip))
        self.serotonin = max(0.10, min(0.95, 0.85 * self.serotonin + 0.15 * ht_target))
        return self.to_dict()

    def to_dict(self) -> dict[str, float]:
        return {
            "noradrenaline": round(self.noradrenaline, 3),
            "dopamine": round(self.dopamine, 3),
            "acetylcholine": round(self.acetylcholine, 3),
            "serotonin": round(self.serotonin, 3),
            "ca1_novelty": round(self.ca1_novelty, 3),
            "free_energy_ema": round(self.free_energy_ema, 4),
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.noradrenaline = float(data.get("noradrenaline", self.noradrenaline))
        self.dopamine = float(data.get("dopamine", self.dopamine))
        self.acetylcholine = float(data.get("acetylcholine", self.acetylcholine))
        self.serotonin = float(data.get("serotonin", self.serotonin))
        self.serotonin_baseline = float(data.get("serotonin_baseline", self.serotonin_baseline))
        self.ca1_novelty = float(data.get("ca1_novelty", self.ca1_novelty))
        self.free_energy_ema = float(data.get("free_energy_ema", self.free_energy_ema))


class SparseEligibilityTracePool:
    """
    Fixed-memory circular FP16 eligibility trace + synaptic tag buffer (replaces dense E_assoc_rec).
    Stores at most `capacity` active `(row_idx, col_idx, trace_fp16, tag_fp16)` entries (~12 B/entry),
    eliminating O(N^2) eligibility matrices while supporting Three-Factor Oja-Hebb and
    Synaptic Tagging & Capture during NREM replay.
    """

    def __init__(self, capacity: int = 32768, device: torch.device | None = None) -> None:
        self.capacity = max(256, int(capacity))
        self.device = device or torch.device("cpu")
        self.row_idx = torch.full((self.capacity,), -1, device=self.device, dtype=torch.int32)
        self.col_idx = torch.full((self.capacity,), -1, device=self.device, dtype=torch.int32)
        self.trace = torch.zeros((self.capacity,), device=self.device, dtype=torch.float16)
        self.tag = torch.zeros((self.capacity,), device=self.device, dtype=torch.float16)
        self.write_ptr: int = 0
        self.count: int = 0

    def nbytes(self) -> int:
        return int(
            self.row_idx.numel() * self.row_idx.element_size()
            + self.col_idx.numel() * self.col_idx.element_size()
            + self.trace.numel() * self.trace.element_size()
            + self.tag.numel() * self.tag.element_size()
        )

    @torch.no_grad()
    def to(self, device: torch.device) -> "SparseEligibilityTracePool":
        self.device = device
        self.row_idx = self.row_idx.to(device=device)
        self.col_idx = self.col_idx.to(device=device)
        self.trace = self.trace.to(device=device)
        self.tag = self.tag.to(device=device)
        return self

    @torch.no_grad()
    def clear(self) -> None:
        self.row_idx.fill_(-1)
        self.col_idx.fill_(-1)
        self.trace.zero_()
        self.tag.zero_()
        self.write_ptr = 0
        self.count = 0

    @torch.no_grad()
    def decay(self, trace_gamma: float = 0.88, tag_gamma: float = 0.985) -> None:
        if self.count == 0:
            return
        n = self.count
        self.trace[:n].mul_(float(trace_gamma))
        self.tag[:n].mul_(float(tag_gamma))

    @torch.no_grad()
    def record_coactivation(
        self,
        post_act: torch.Tensor,
        pre_act: torch.Tensor,
        *,
        alpha: float = 0.25,
        max_post: int = 32,
        max_pre: int = 32,
        tag_boost: float = 1.0,
        zero_diag: bool = False,
    ) -> int:
        """
        Record sparse postsynaptic x presynaptic co-activations into the FP16 ring buffer.
        Never allocates a dense [N_post, N_pre] matrix.
        """
        post_f = post_act.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        pre_f = pre_act.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        kp = min(int(max_post), int(post_f.numel()))
        kq = min(int(max_pre), int(pre_f.numel()))
        if kp == 0 or kq == 0:
            return 0
        # Top-k pre-filter avoids scanning full 16k+ vectors, then keep ONLY strictly active pairs
        p_vals, nz_post = torch.topk(post_f, k=kp, largest=True, sorted=False)
        q_vals, nz_pre = torch.topk(pre_f, k=kq, largest=True, sorted=False)
        pm = p_vals > 0
        qm = q_vals > 0
        p_vals, nz_post = p_vals[pm], nz_post[pm]
        q_vals, nz_pre = q_vals[qm], nz_pre[qm]
        kp_a = int(nz_post.numel())
        kq_a = int(nz_pre.numel())
        if kp_a == 0 or kq_a == 0:
            return 0

        r_grid = nz_post.unsqueeze(1).expand(kp_a, kq_a).reshape(-1)
        c_grid = nz_pre.unsqueeze(0).expand(kp_a, kq_a).reshape(-1)
        coact = (p_vals.unsqueeze(1) * q_vals.unsqueeze(0)).reshape(-1) * float(alpha)
        if zero_diag:
            nd = r_grid != c_grid
            r_grid, c_grid, coact = r_grid[nd], c_grid[nd], coact[nd]
        m = int(r_grid.numel())
        if m == 0:
            return 0
        if m > self.capacity:
            top = torch.topk(coact.abs(), k=self.capacity, largest=True, sorted=False).indices
            r_grid = r_grid.index_select(0, top)
            c_grid = c_grid.index_select(0, top)
            coact = coact.index_select(0, top)
            m = self.capacity

        end = self.write_ptr + m
        tag_vals = (coact.abs() * float(tag_boost)).clamp_(0.0, 4.0).to(torch.float16)
        tr_vals = coact.clamp_(-4.0, 4.0).to(torch.float16)
        r_i32 = r_grid.to(torch.int32)
        c_i32 = c_grid.to(torch.int32)

        if end <= self.capacity:
            self.row_idx[self.write_ptr:end].copy_(r_i32)
            self.col_idx[self.write_ptr:end].copy_(c_i32)
            self.trace[self.write_ptr:end].copy_(tr_vals)
            self.tag[self.write_ptr:end].copy_(tag_vals)
        else:
            first = self.capacity - self.write_ptr
            rem = m - first
            self.row_idx[self.write_ptr:].copy_(r_i32[:first])
            self.col_idx[self.write_ptr:].copy_(c_i32[:first])
            self.trace[self.write_ptr:].copy_(tr_vals[:first])
            self.tag[self.write_ptr:].copy_(tag_vals[:first])
            self.row_idx[:rem].copy_(r_i32[first:])
            self.col_idx[:rem].copy_(c_i32[first:])
            self.trace[:rem].copy_(tr_vals[first:])
            self.tag[:rem].copy_(tag_vals[first:])

        self.write_ptr = end % self.capacity
        self.count = min(self.capacity, self.count + m)
        return m

    @torch.no_grad()
    def active_entries(self, *, min_abs: float = 1e-4, use_tags: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.count == 0:
            empty_i = torch.empty((0,), device=self.device, dtype=torch.int32)
            empty_f = torch.empty((0,), device=self.device, dtype=torch.float32)
            return empty_i, empty_i, empty_f
        n = self.count
        r = self.row_idx[:n]
        c = self.col_idx[:n]
        v = (self.tag[:n] if use_tags else self.trace[:n]).float()
        mask = (r >= 0) & (c >= 0) & (v.abs() >= float(min_abs))
        return r[mask], c[mask], v[mask]

    @torch.no_grad()
    def invalidate_oob(self, max_rows: int, max_cols: int) -> None:
        """Drop entries whose indices exceed resized matrix dimensions after compaction."""
        if self.count == 0:
            return
        n = self.count
        oob = (self.row_idx[:n] >= max_rows) | (self.col_idx[:n] >= max_cols)
        if bool(oob.any().item()):
            self.row_idx[:n].masked_fill_(oob, -1)
            self.col_idx[:n].masked_fill_(oob, -1)
            self.trace[:n].masked_fill_(oob, 0)
            self.tag[:n].masked_fill_(oob, 0)


class ThreeFactorPlasticity:
    """
    Applies neuromodulated Three-Factor Oja-Hebb plasticity with Dale's Law sign preservation,
    Stochastic Rounding, Synaptic Tagging & Capture, and Structural Rewiring after SHY pruning.
    """

    @staticmethod
    @torch.no_grad()
    def consolidate_pool(
        matrix: QuantizedSynapseMatrix,
        pool: SparseEligibilityTracePool,
        *,
        modulator: float,
        lr: float,
        oja_lambda: float = 0.04,
        post_activity: torch.Tensor | None = None,
        inhibitory_mask: torch.Tensor | None = None,
        zero_diag: bool = False,
        use_tags: bool = False,
        clamp_max: float = 1.5,
    ) -> int:
        r_idx, c_idx, e_val = pool.active_entries(use_tags=use_tags)
        if r_idx.numel() == 0 or abs(float(modulator) * float(lr)) < 1e-8:
            return 0
        m_rows, n_cols = matrix.shape
        valid = (r_idx < m_rows) & (c_idx < n_cols)
        if not bool(valid.all().item()):
            r_idx = r_idx[valid]
            c_idx = c_idx[valid]
            e_val = e_val[valid]
        if r_idx.numel() == 0:
            return 0
        return matrix.three_factor_sparse_update(
            row_idx=r_idx,
            col_idx=c_idx,
            eligibility=e_val,
            modulator=float(modulator),
            lr=float(lr),
            oja_lambda=float(oja_lambda),
            post_activity=post_activity,
            inhibitory_mask=inhibitory_mask,
            zero_diag=zero_diag,
            clamp_max=float(clamp_max),
        )

    @staticmethod
    @torch.no_grad()
    def rewire_after_shy(
        matrix: QuantizedSynapseMatrix,
        pool: SparseEligibilityTracePool,
        *,
        max_rewire: int = 256,
        init_weight: float = 0.06,
        inhibitory_mask: torch.Tensor | None = None,
        zero_diag: bool = False,
    ) -> int:
        """
        Structural rewiring in constant VRAM budget: fills zeroed/pruned slots in `matrix`
        at the strongest tagged `(post, pre)` pairs from `pool`, honoring Dale's Law signs.
        """
        r_idx, c_idx, tags = pool.active_entries(min_abs=0.05, use_tags=True)
        if r_idx.numel() == 0 or max_rewire <= 0:
            return 0
        if hasattr(matrix, "rewire_blocks_in_place"):
            m_rows, n_cols = matrix.shape
            y_act = torch.zeros((m_rows,), device=matrix.device, dtype=torch.float32)
            x_act = torch.zeros((n_cols,), device=matrix.device, dtype=torch.float32)
            y_act.scatter_add_(0, r_idx.long().clamp(0, m_rows - 1), tags.abs())
            x_act.scatter_add_(0, c_idx.long().clamp(0, n_cols - 1), tags.abs())
            return int(matrix.rewire_blocks_in_place(y_act, x_act, max_rewire_blocks=max(1, max_rewire // 16)))
        m_rows, n_cols = matrix.shape
        valid = (r_idx < m_rows) & (c_idx < n_cols)
        if zero_diag:
            valid = valid & (r_idx != c_idx)
        r_idx = r_idx[valid]
        c_idx = c_idx[valid]
        tags = tags[valid]
        if r_idx.numel() == 0:
            return 0

        k = min(int(max_rewire), int(tags.numel()))
        top = torch.topk(tags, k=k, largest=True, sorted=False).indices
        r_sel = r_idx.index_select(0, top).long()
        c_sel = c_idx.index_select(0, top).long()

        # Only rewire positions that are currently pruned (zero), preserving budget & strong synapses
        uniq_rows, inv = torch.unique(r_sel, return_inverse=True)
        w_rows = matrix.dequant_rows(uniq_rows, out_dtype=torch.float32)
        cur_vals = w_rows[inv, c_sel]
        is_zero = cur_vals == 0.0
        n_rewired = int(is_zero.sum().item())
        if n_rewired == 0:
            return 0

        signs = torch.ones_like(cur_vals)
        if inhibitory_mask is not None:
            inh = inhibitory_mask.to(device=matrix.device, dtype=torch.bool)
            signs = torch.where(inh.index_select(0, c_sel), -1.0, 1.0)
        new_w = signs * float(init_weight)
        w_rows[inv[is_zero], c_sel[is_zero]] = new_w[is_zero]
        matrix.set_rows(uniq_rows, w_rows, stochastic=True)
        return n_rewired
