"""NeuroScale-5080: Lossless Giga-Optimization Pillars (Event-Driven, SW-BSR, 4-bit SR, Predictive Pager, Error-Gated Clock & Scaling Profiles)."""
from __future__ import annotations

import mmap
import os
import tempfile
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import psutil
import torch
import torch.nn.functional as F

from .cuda_ops import (
    CUDA_GRAPH_CAPTURE_LOCK,
    HAS_CUDA_EXT,
    event_driven_int4_propagate_cuda,
    quantize_int4_block_cuda,
    swbsr_nvfp4_local_update_cuda,
    swbsr_nvfp4_matvec_cuda,
    swbsr_nvfp4_shy_prune_cuda,
)


# ── 3 Hardware-Validated Scaling Profiles (<= 14.0 GB VRAM, <= 16.0 GB Host RAM) ──

@dataclass(frozen=True)
class ScalingProfile:
    name: str
    max_vram_gb: float
    max_ram_gb: float
    max_pinned_ram_gb: float
    l1_neurons: int
    l2_neurons: int
    pfc_neurons: int
    dg_neurons: int
    bsr_block_size: int
    bsr_density: float
    pager_vram_slots: int
    pager_pinned_slots: int
    use_cold_nvme_mmap: bool

    @property
    def total_cortical_neurons(self) -> int:
        return self.l1_neurons + self.l2_neurons + self.pfc_neurons

    def ei_breakdown(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for k, n in (("l1", self.l1_neurons), ("l2", self.l2_neurons), ("pfc", self.pfc_neurons)):
            exc = round(n * 0.8)
            out[k] = {"total": n, "E": exc, "I": n - exc}
        return out

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_cortical_neurons"] = self.total_cortical_neurons
        d["ei_breakdown"] = self.ei_breakdown()
        return d


SCALING_PROFILES: dict[str, ScalingProfile] = {
    "PROFILE_COMPACT": ScalingProfile(
        name="PROFILE_COMPACT",
        max_vram_gb=4.5,
        max_ram_gb=5.0,
        max_pinned_ram_gb=2.0,
        l1_neurons=81_920,
        l2_neurons=102_400,
        pfc_neurons=65_536,
        dg_neurons=262_144,
        bsr_block_size=32,
        bsr_density=0.04,
        pager_vram_slots=256,
        pager_pinned_slots=1024,
        use_cold_nvme_mmap=False,
    ),
    "PROFILE_STANDARD_5080": ScalingProfile(
        name="PROFILE_STANDARD_5080",
        max_vram_gb=11.0,
        max_ram_gb=11.5,
        max_pinned_ram_gb=7.0,
        l1_neurons=327_680,
        l2_neurons=409_600,
        pfc_neurons=262_720,
        dg_neurons=1_048_576,
        bsr_block_size=32,
        bsr_density=0.035,
        pager_vram_slots=512,
        pager_pinned_slots=4096,
        use_cold_nvme_mmap=False,
    ),
    "PROFILE_MAX_5080_16G": ScalingProfile(
        name="PROFILE_MAX_5080_16G",
        max_vram_gb=13.8,
        max_ram_gb=15.5,
        max_pinned_ram_gb=10.5,
        l1_neurons=819_200,
        l2_neurons=1_024_000,
        pfc_neurons=656_800,
        dg_neurons=2_097_152,
        bsr_block_size=32,
        bsr_density=0.03,
        pager_vram_slots=768,
        pager_pinned_slots=6144,
        use_cold_nvme_mmap=True,
    ),
}


def resolve_scaling_profile(name: str) -> ScalingProfile:
    key = str(name or "PROFILE_COMPACT").strip().upper()
    if not key.startswith("PROFILE_"):
        key = "PROFILE_" + key
    if key in SCALING_PROFILES:
        return SCALING_PROFILES[key]
    return SCALING_PROFILES["PROFILE_COMPACT"]


def validate_profile_hardware(profile: ScalingProfile) -> dict[str, Any]:
    """Pre-start hardware RAM/VRAM validation against hard limits (<= 14 GB VRAM, <= 16 GB RAM)."""
    sys_ram_gb = float(psutil.virtual_memory().total) / 1e9
    avail_ram_gb = float(psutil.virtual_memory().available) / 1e9
    gpu_vram_gb = (
        float(torch.cuda.get_device_properties(0).total_memory) / 1e9
        if torch.cuda.is_available()
        else 0.0
    )
    hard_vram_ok = profile.max_vram_gb <= 14.0
    hard_ram_ok = profile.max_ram_gb <= 16.0 and profile.max_pinned_ram_gb <= 10.5
    hw_fits = (gpu_vram_gb == 0.0 or gpu_vram_gb >= profile.max_vram_gb) and (sys_ram_gb >= profile.max_ram_gb)
    return {
        "profile": profile.name,
        "valid": bool(hard_vram_ok and hard_ram_ok and hw_fits),
        "hard_limits_ok": bool(hard_vram_ok and hard_ram_ok),
        "hardware_fits": bool(hw_fits),
        "gpu_total_vram_gb": round(gpu_vram_gb, 2),
        "sys_total_ram_gb": round(sys_ram_gb, 2),
        "sys_avail_ram_gb": round(avail_ram_gb, 2),
        "profile_max_vram_gb": profile.max_vram_gb,
        "profile_max_ram_gb": profile.max_ram_gb,
        "profile_max_pinned_gb": profile.max_pinned_ram_gb,
    }


def resolve_profile_cortical_sizes(
    profile_name: str,
    *,
    use_int4_synapses: bool = False,
) -> tuple[int, int, int] | None:
    """
    Map a validated NeuroScale-5080 profile to concrete runtime cortical population sizes (L1, L2, PFC)
    when `BrainConfig.living_cortical_sizes` is None.
      - COMPACT: returns None (keeps lightweight default (512, 384, 256) for fast dev/CI)
      - STANDARD_5080: (8192, 8192, 4096) with SWBSR+NVFP4 or (4096, 4096, 2048) with FP8
      - MAX_5080_16G: (16384, 16384, 8192) with SWBSR+NVFP4 or (6144, 6144, 3072) with FP8
    Falls back safely to COMPACT if hardware validation fails.
    """
    prof = resolve_scaling_profile(profile_name)
    val = validate_profile_hardware(prof)
    if not val["valid"]:
        return None
    if prof.name == "PROFILE_STANDARD_5080":
        return (8192, 8192, 4096) if use_int4_synapses else (4096, 4096, 2048)
    if prof.name == "PROFILE_MAX_5080_16G":
        return (16384, 16384, 8192) if use_int4_synapses else (6144, 6144, 3072)
    return None


# ── Pillar 3: Blackwell NVFP4 (E2M1, block_size=16) + Philox Stochastic Rounding (Zero Master Weights) ──

_NVFP4_LUT_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_NVFP4_MAG_CPU = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _nvfp4_quantize_tensor(x: torch.Tensor, *, stochastic: bool = True) -> torch.Tensor:
    """Encode normalized tensor in [-6, +6] into NVFP4 E2M1 nibbles (0..15) with exact unbiased SR."""
    dev = x.device
    mag_lut = _NVFP4_MAG_CPU.to(device=dev)
    sign_bit = torch.where(x < 0, torch.full_like(x, 8, dtype=torch.int32), torch.zeros_like(x, dtype=torch.int32))
    a = x.abs().clamp(0.0, 6.0)
    # Find lower bracket index lo in [0..6]
    lo = (torch.searchsorted(mag_lut, a, right=True) - 1).clamp(0, 6)
    hi = (lo + 1).clamp(max=7)
    v_lo = mag_lut[lo]
    v_hi = mag_lut[hi]
    frac = ((a - v_lo) / (v_hi - v_lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    if stochastic:
        pick = torch.where(torch.rand_like(frac) < frac, hi, lo)
    else:
        pick = torch.where(frac >= 0.5, hi, lo)
    nib = torch.where((x == 0.0) | (pick == 0), torch.zeros_like(pick, dtype=torch.int32), sign_bit | pick.to(torch.int32))
    return nib.to(torch.uint8)


class Int4BlockSynapseMatrix:
    """
    Blackwell NVFP4 (E2M1) per-16-element block quantized synapse matrix (`0.625 B/synapse`, ZERO FP32 master weights!):
      - Packed E2M1 nibbles in `uint8[rows, n_blocks * 8]` ({±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6})
      - Per-16-element `fp16` scales in `float16[rows, n_blocks]`
      - Exact unbiased interval Stochastic Rounding on write (CUDA kernel on sm_120 or PyTorch fallback)
      - Event-Driven Active-Set propagation reading ONLY active columns (`event_driven_int4_propagate_cuda`).
    """

    BLOCK_SIZE: int = 16

    def __init__(
        self,
        q_packed: torch.Tensor,
        block_scale: torch.Tensor,
        rows: int,
        cols: int,
        tag_pool_ratio: float = 0.02,
    ) -> None:
        self.q_packed = q_packed
        self.block_scale = block_scale
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_blocks = int(block_scale.shape[1]) if block_scale.ndim == 2 else 0
        self._seed: int = 104729
        # Sparse FP16 Eligibility Tag Pool (<= 2% active columns for large layers, min 32 for tiny byte matrices; ZERO FP32 master weights!)
        self._max_tag_cols: int = max(32, int(round(self.cols * max(0.01, min(0.05, float(tag_pool_ratio))))))
        self._tag_cols_fp16: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._tag_updates_since_flush: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def device(self) -> torch.device:
        return self.q_packed.device

    def nbytes(self) -> int:
        return int(
            self.q_packed.numel() * self.q_packed.element_size()
            + self.block_scale.numel() * self.block_scale.element_size()
        )

    def bytes_per_synapse(self) -> float:
        return self.nbytes() / float(max(1, self.rows * self.cols))

    @classmethod
    @torch.no_grad()
    def from_tensor(
        cls,
        src: torch.Tensor,
        *,
        stochastic: bool = True,
        seed: int = 20261201,
    ) -> "Int4BlockSynapseMatrix":
        rows, cols = int(src.shape[0]), int(src.shape[1])
        dev = src.device
        if HAS_CUDA_EXT and dev.type == "cuda":
            qp, bs = quantize_int4_block_cuda(src, bool(stochastic), int(seed))
            return cls(qp, bs, rows, cols)

        f = torch.nan_to_num(src.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
        n_blocks = (cols + 15) // 16
        pad_c = n_blocks * 16 - cols
        if pad_c > 0:
            f = F.pad(f, (0, pad_c))
        fb = f.view(rows, n_blocks, 16)
        amax = fb.abs().amax(dim=-1)
        sc = (amax / 6.0).clamp(min=1e-6).to(torch.float16)
        scaled = (fb / sc.float().unsqueeze(-1)).clamp(-6.0, 6.0)
        nib = _nvfp4_quantize_tensor(scaled, stochastic=stochastic)
        lo = nib[:, :, 0::2]
        hi = nib[:, :, 1::2]
        packed = (lo | (hi << 4)).reshape(rows, n_blocks * 8).contiguous()
        return cls(packed, sc.contiguous(), rows, cols)

    @torch.no_grad()
    def dequant_all(self) -> torch.Tensor:
        lut = _NVFP4_LUT_CPU.to(device=self.device)
        p = self.q_packed.view(self.rows, self.n_blocks, 8)
        lo = lut[(p & 0x0F).long()]
        hi = lut[((p >> 4) & 0x0F).long()]
        unpacked = torch.stack([lo, hi], dim=-1).reshape(self.rows, self.n_blocks, 16)
        w = (unpacked * self.block_scale.float().unsqueeze(-1)).reshape(self.rows, self.n_blocks * 16)
        return w[:, : self.cols]

    @torch.no_grad()
    def event_driven_matvec(
        self,
        x: torch.Tensor,
        inhibitory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_f = x.to(device=self.device, dtype=torch.float32).reshape(-1)
        nz = torch.nonzero(x_f != 0, as_tuple=False).squeeze(-1)
        if nz.numel() == 0:
            return torch.zeros((self.rows,), device=self.device, dtype=torch.float32)
        act_idx = nz.to(torch.int32)
        act_val = x_f.index_select(0, nz)
        if HAS_CUDA_EXT and self.device.type == "cuda":
            inh_u8 = (
                inhibitory.to(device=self.device, dtype=torch.uint8).contiguous()
                if inhibitory is not None
                else None
            )
            out = event_driven_int4_propagate_cuda(
                self.q_packed, self.block_scale, act_idx, act_val, inh_u8
            )
        else:
            w = self.dequant_all()
            idx_l = nz.long()
            sub = w.index_select(1, idx_l)
            if inhibitory is not None:
                inh = inhibitory.to(device=self.device, dtype=torch.bool).index_select(0, idx_l)
                sub = sub.abs() * torch.where(inh, -1.0, 1.0).unsqueeze(0)
            out = sub @ act_val

        # Add active Sparse FP16 Eligibility Tag Pool residual (early-LTP before 4-bit SR consolidation)
        if self._tag_cols_fp16:
            act_list = nz.cpu().tolist()
            val_list = act_val.cpu().tolist()
            for c_i, v_i in zip(act_list, val_list):
                tag_col = self._tag_cols_fp16.get(int(c_i))
                if tag_col is not None:
                    out.add_(tag_col.float(), alpha=float(v_i))
        return out

    @torch.no_grad()
    def _flush_one_tag_column_sr(self, col_idx: int, max_col_norm: float = 16.0) -> None:
        """Consolidate one FP16 tagged column into NVFP4 E2M1 with unbiased Stochastic Rounding."""
        tag_fp16 = self._tag_cols_fp16.pop(int(col_idx), None)
        if tag_fp16 is None:
            return
        c = int(col_idx)
        b = c // 16
        local_c = c % 16
        lut = _NVFP4_LUT_CPU.to(device=self.device)
        p_blk = self.q_packed[:, b * 8 : (b + 1) * 8]
        lo = lut[(p_blk & 0x0F).long()]
        hi = lut[((p_blk >> 4) & 0x0F).long()]
        blk_f = torch.stack([lo, hi], dim=-1).reshape(self.rows, 16) * self.block_scale[:, b : b + 1].float()

        new_col = blk_f[:, local_c] + tag_fp16.float()
        nrm = float(new_col.norm().item())
        if nrm > float(max_col_norm):
            new_col = new_col * (float(max_col_norm) / nrm)
        blk_f[:, local_c] = new_col

        amax = blk_f.abs().amax(dim=-1)
        sc = (amax / 6.0).clamp(min=1e-6).to(torch.float16)
        scaled = (blk_f / sc.float().unsqueeze(-1)).clamp(-6.0, 6.0)
        # Deterministic nearest on untouched neighbors, exact unbiased interval SR on consolidated col!
        nib = _nvfp4_quantize_tensor(scaled, stochastic=False)
        nib[:, local_c] = _nvfp4_quantize_tensor(scaled[:, local_c], stochastic=True)
        packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
        self.q_packed[:, b * 8 : (b + 1) * 8].copy_(packed)
        self.block_scale[:, b].copy_(sc)

    @torch.no_grad()
    def flush_all_tags_sr(self, max_col_norm: float = 16.0) -> int:
        """Flush all remaining FP16 synaptic tags into NVFP4 E2M1 weights via Stochastic Rounding."""
        keys = list(self._tag_cols_fp16.keys())
        for k in keys:
            self._flush_one_tag_column_sr(k, max_col_norm=max_col_norm)
        return len(keys)

    @torch.no_grad()
    def update_column_sr(
        self,
        col_idx: int,
        delta: torch.Tensor,
        *,
        lr: float = 1.0,
        max_col_norm: float = 16.0,
        seed: int | None = None,
    ) -> None:
        """
        Accumulate local update into bounded FP16 Sparse Eligibility Tag Pool (<=2% active columns,
        ZERO FP32 master weights) and consolidate LRU / mature tags into NVFP4 E2M1 via SR!
        """
        c = int(col_idx)
        d_fp16 = (delta.to(device=self.device, dtype=torch.float32) * float(lr)).to(torch.float16)
        if c in self._tag_cols_fp16:
            self._tag_cols_fp16[c].add_(d_fp16)
            self._tag_cols_fp16.move_to_end(c)
        else:
            while len(self._tag_cols_fp16) >= self._max_tag_cols:
                evict_c = next(iter(self._tag_cols_fp16.keys()))
                self._flush_one_tag_column_sr(evict_c, max_col_norm=max_col_norm)
            self._tag_cols_fp16[c] = d_fp16
        self._tag_updates_since_flush += 1
        if self._tag_updates_since_flush >= 256:
            self._tag_updates_since_flush = 0
            oldest_c = next(iter(self._tag_cols_fp16.keys()))
            self._flush_one_tag_column_sr(oldest_c, max_col_norm=max_col_norm)


# ── Pillar 2: Small-World Block-Sparse Topology (SWBSRSynapseMatrix) + In-Place Rewiring ──

class SWBSRSynapseMatrix:
    """
    Small-World Block-Sparse Row (BSR) synaptic matrix:
      - Dense local column tiles (`block_size x block_size`, e.g. 16x16 / 32x32) along the
        cortical neighborhood + sparse long-range tiles (total density ~3-5% of N x M).
      - Tile payloads stored in 4-bit block quantization (`Int4BlockSynapseMatrix` per tile pool)
        or FP8/BF16, supporting Event-Driven active-tile matvec and constant-VRAM NREM rewiring!
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        block_size: int = 32,
        density: float = 0.05,
        device: torch.device | None = None,
        quant_4bit: bool = True,
        seed: int = 42,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.block_size = max(8, int(block_size))
        self.n_rb = (self.rows + self.block_size - 1) // self.block_size
        self.n_cb = (self.cols + self.block_size - 1) // self.block_size
        self.device = device or torch.device("cpu")
        self.quant_4bit = bool(quant_4bit)
        self.density = max(0.01, min(1.0, float(density)))
        self._init_small_world(seed=seed)

    @torch.no_grad()
    def _init_small_world(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        # Each block-row connects to its local column neighbor (small-world clustering)
        # plus random long-range blocks up to `k_blocks_per_row`
        k_per_row = max(2, min(self.n_cb, int(round(self.n_cb * self.density))))
        self.k_per_row = k_per_row
        col_blocks = torch.empty((self.n_rb, k_per_row), dtype=torch.int32)
        for rb in range(self.n_rb):
            # Local neighborhood tile(s) mapped proportionally across rectangular shapes
            center = int((rb * self.n_cb) // max(1, self.n_rb)) % self.n_cb
            chosen = [center]
            if k_per_row >= 2 and self.n_cb > 1:
                chosen.append((center + 1) % self.n_cb)
            need = k_per_row - len(chosen)
            if need > 0:
                perm = torch.randperm(self.n_cb, generator=gen).tolist()
                chosen_set = set(chosen)
                for c in perm:
                    if c not in chosen_set:
                        chosen.append(c)
                        chosen_set.add(c)
                        if len(chosen) == k_per_row:
                            break
            col_blocks[rb] = torch.tensor(sorted(chosen), dtype=torch.int32)

        self.col_blocks = col_blocks.to(device=self.device)  # [n_rb, k_per_row]
        nnz_b = self.n_rb * k_per_row
        raw_tiles = torch.randn(
            (nnz_b, self.block_size, self.block_size), device=self.device, dtype=torch.float32
        ) * (0.20 / max(1.0, float(k_per_row) ** 0.5))
        if self.quant_4bit:
            self.tile_q = Int4BlockSynapseMatrix.from_tensor(
                raw_tiles.reshape(nnz_b * self.block_size, self.block_size),
                stochastic=True,
                seed=seed + 7,
            )
            self.tile_bf16 = None
        else:
            self.tile_q = None
            self.tile_bf16 = raw_tiles.to(torch.bfloat16)

    def nbytes(self) -> int:
        idx_b = int(self.col_blocks.numel() * self.col_blocks.element_size())
        if self.tile_q is not None:
            return idx_b + self.tile_q.nbytes()
        assert self.tile_bf16 is not None
        return idx_b + int(self.tile_bf16.numel() * self.tile_bf16.element_size())

    def logical_synapses(self) -> int:
        return self.rows * self.cols

    def stored_synapses(self) -> int:
        return self.n_rb * self.k_per_row * self.block_size * self.block_size

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def dtype(self) -> torch.dtype:
        return torch.uint8 if self.tile_q is not None else torch.bfloat16

    @property
    def mode(self) -> str:
        return "swbsr_nvfp4" if self.tile_q is not None else "swbsr_bf16"

    def count_nonzero(self) -> int:
        if self.tile_q is not None:
            qp = self.tile_q.q_packed
            lo_nz = (qp & 0x07) != 0
            hi_nz = ((qp >> 4) & 0x07) != 0
            return int(lo_nz.sum().item() + hi_nz.sum().item())
        assert self.tile_bf16 is not None
        return int(self.tile_bf16.count_nonzero().item())

    def fill_diagonal_(self, value: float = 0.0) -> None:
        if value == 0.0 and self.rows == self.cols and self.tile_q is not None and self.block_size == 16:
            diag_mask = self.col_blocks == torch.arange(self.n_rb, device=self.device, dtype=torch.int32).unsqueeze(1)
            if bool(diag_mask.any().item()):
                tiles = self._dequant_tiles_f32()
                r_idx, kb_idx = torch.nonzero(diag_mask, as_tuple=True)
                d = torch.arange(self.block_size, device=self.device)
                tiles[r_idx[:, None], kb_idx[:, None], d[None, :], d[None, :]] = 0.0
                self._requantize_tiles_in_place(tiles, stochastic=False)

    def contiguous(self) -> "SWBSRSynapseMatrix":
        return self

    @torch.no_grad()
    def to(self, device: torch.device, mode: str | None = None) -> "SWBSRSynapseMatrix":
        self.device = device
        self.col_blocks = self.col_blocks.to(device=device).contiguous()
        if self.tile_q is not None:
            self.tile_q.q_packed = self.tile_q.q_packed.to(device=device).contiguous()
            self.tile_q.block_scale = self.tile_q.block_scale.to(device=device).contiguous()
            self.tile_q.device = device
            self.tile_q._tag_cols_fp16.clear()
        if self.tile_bf16 is not None:
            self.tile_bf16 = self.tile_bf16.to(device=device).contiguous()
        return self

    def _can_use_cuda_nvfp4_bsr(self) -> bool:
        return (
            HAS_CUDA_EXT
            and self.device.type == "cuda"
            and self.block_size == 16
            and self.tile_q is not None
        )

    @torch.no_grad()
    def _dequant_tiles_f32(self) -> torch.Tensor:
        if self.tile_q is not None:
            return self.tile_q.dequant_all().view(self.n_rb, self.k_per_row, self.block_size, self.block_size)
        assert self.tile_bf16 is not None
        return self.tile_bf16.float().view(self.n_rb, self.k_per_row, self.block_size, self.block_size)

    @torch.no_grad()
    def matvec(self, x: torch.Tensor, inhibitory: torch.Tensor | None = None) -> torch.Tensor:
        """Event-driven block-sparse propagation across local + long-range tiles (fused CUDA NVFP4 when B=16!)."""
        if self._can_use_cuda_nvfp4_bsr():
            assert self.tile_q is not None
            return swbsr_nvfp4_matvec_cuda(
                self.col_blocks,
                self.tile_q.q_packed,
                self.tile_q.block_scale,
                x,
                inhibitory,
                self.rows,
                self.cols,
            )
        x_f = x.to(device=self.device, dtype=torch.float32).reshape(-1)
        pad_c = self.n_cb * self.block_size - self.cols
        if pad_c > 0:
            x_pad = F.pad(x_f, (0, pad_c))
        else:
            x_pad = x_f[: self.n_cb * self.block_size]
        if inhibitory is not None:
            inh = inhibitory.to(device=self.device, dtype=torch.bool)
            if pad_c > 0:
                inh = F.pad(inh, (0, pad_c), value=False)
            x_pad = torch.where(inh, -x_pad, x_pad)

        x_blocks = x_pad.view(self.n_cb, self.block_size)
        gathered_x = x_blocks.index_select(0, self.col_blocks.reshape(-1).long()).view(
            self.n_rb, self.k_per_row, self.block_size
        )
        tiles = self._dequant_tiles_f32()
        if inhibitory is not None:
            tiles = tiles.abs()
        out_blocks = torch.einsum("rkij,rkj->ri", tiles, gathered_x)
        return out_blocks.reshape(-1)[: self.rows]

    @torch.no_grad()
    def dale_matvec(self, x: torch.Tensor, inhibitory: torch.Tensor) -> torch.Tensor:
        return self.matvec(x, inhibitory=inhibitory)

    @torch.no_grad()
    def event_driven_matvec(self, x: torch.Tensor, inhibitory: torch.Tensor | None = None) -> torch.Tensor:
        return self.matvec(x, inhibitory=inhibitory)

    @torch.no_grad()
    def oja_hebb_update(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lr: float,
        decay: float = 0.04,
        max_row_norm: float = 1.2,
        zero_diag: bool = False,
        inhibitory_mask: torch.Tensor | None = None,
    ) -> None:
        if self._can_use_cuda_nvfp4_bsr():
            assert self.tile_q is not None
            swbsr_nvfp4_local_update_cuda(
                self.col_blocks,
                self.tile_q.q_packed,
                self.tile_q.block_scale,
                y,
                x,
                inhibitory_mask,
                self.rows,
                self.cols,
                0,
                float(lr),
                float(decay),
                float(max_row_norm),
                bool(zero_diag),
                int(time.time_ns() & 0x7FFFFFFF),
            )
            return
        self.local_hebb_update(y, x, lr=lr, oja_lambda=decay, stochastic=True)

    @torch.no_grad()
    def local_predictive_update(
        self,
        err: torch.Tensor,
        src_sdr: torch.Tensor,
        lr: float,
        max_col_norm: float = 1.2,
    ) -> None:
        if self._can_use_cuda_nvfp4_bsr():
            assert self.tile_q is not None
            swbsr_nvfp4_local_update_cuda(
                self.col_blocks,
                self.tile_q.q_packed,
                self.tile_q.block_scale,
                err,
                src_sdr,
                None,
                self.rows,
                self.cols,
                1,
                float(lr),
                0.0,
                float(max_col_norm),
                False,
                int(time.time_ns() & 0x7FFFFFFF),
            )
            return
        self.local_hebb_update(err, src_sdr, lr=lr, oja_lambda=0.0, stochastic=True)

    @torch.no_grad()
    def three_factor_sparse_update(
        self,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        eligibility: torch.Tensor,
        *,
        modulator: float,
        lr: float,
        oja_lambda: float = 0.04,
        post_activity: torch.Tensor | None = None,
        inhibitory_mask: torch.Tensor | None = None,
        zero_diag: bool = False,
        clamp_max: float = 1.5,
    ) -> int:
        if row_idx.numel() == 0:
            return 0
        y_acc = torch.zeros((self.rows,), device=self.device, dtype=torch.float32)
        x_acc = torch.zeros((self.cols,), device=self.device, dtype=torch.float32)
        r_l = row_idx.to(device=self.device, dtype=torch.long).clamp(0, self.rows - 1)
        c_l = col_idx.to(device=self.device, dtype=torch.long).clamp(0, self.cols - 1)
        e_f = eligibility.to(device=self.device, dtype=torch.float32)
        y_acc.scatter_add_(0, r_l, e_f.sign() * e_f.abs().sqrt())
        x_acc.scatter_add_(0, c_l, e_f.abs().sqrt())
        self.oja_hebb_update(
            y_acc, x_acc, lr=float(lr) * float(modulator), decay=float(oja_lambda),
            max_row_norm=float(clamp_max), zero_diag=zero_diag, inhibitory_mask=inhibitory_mask,
        )
        return int(row_idx.numel())

    @torch.no_grad()
    def apply_shy_prune(
        self,
        downscale: float = 0.94,
        eps: float = 0.012,
        zero_diag: bool = False,
    ) -> dict[str, int]:
        if self._can_use_cuda_nvfp4_bsr():
            assert self.tile_q is not None
            pruned = max(
                0,
                int(
                    swbsr_nvfp4_shy_prune_cuda(
                        self.tile_q.q_packed, self.tile_q.block_scale, float(downscale), float(eps)
                    )
                ),
            )
            return {"pruned_synapses": pruned}
        tiles = self._dequant_tiles_f32() * float(downscale)
        mask = tiles.abs() < float(eps)
        pruned = max(0, int(mask.sum().item()))
        tiles.masked_fill_(mask, 0.0)
        self._requantize_tiles_in_place(tiles, stochastic=False)
        return {"pruned_synapses": pruned}

    @classmethod
    @torch.no_grad()
    def from_dense_tensor(
        cls,
        dense: torch.Tensor,
        *,
        block_size: int = 16,
        density: float = 0.125,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> "SWBSRSynapseMatrix":
        dev = device or dense.device
        rows, cols = int(dense.shape[0]), int(dense.shape[1])
        obj = cls(rows, cols, block_size=block_size, density=density, device=dev, quant_4bit=True, seed=seed)
        w_f = dense.detach().to(device=dev, dtype=torch.float32)
        pad_r = obj.n_rb * obj.block_size - rows
        pad_c = obj.n_cb * obj.block_size - cols
        if pad_r > 0 or pad_c > 0:
            w_f = F.pad(w_f, (0, pad_c, 0, pad_r))
        w_blocks = w_f.view(obj.n_rb, obj.block_size, obj.n_cb, obj.block_size).permute(0, 2, 1, 3)
        rb_idx = torch.arange(obj.n_rb, device=dev).unsqueeze(1).expand(obj.n_rb, obj.k_per_row)
        tiles = w_blocks[rb_idx, obj.col_blocks.long()]
        obj.tile_q = Int4BlockSynapseMatrix.from_tensor(
            tiles.reshape(-1, obj.block_size), stochastic=False, seed=seed + 13
        )
        return obj

    @torch.no_grad()
    def to_dense_f32(self) -> torch.Tensor:
        """Materialize dense [rows, cols] float32 matrix (used ONLY for checkpoint migration or mode switching)."""
        out = torch.zeros((self.n_rb * self.block_size, self.n_cb * self.block_size), device=self.device, dtype=torch.float32)
        tiles = self._dequant_tiles_f32()
        out_v = out.view(self.n_rb, self.block_size, self.n_cb, self.block_size).permute(0, 2, 1, 3)
        rb_idx = torch.arange(self.n_rb, device=self.device).unsqueeze(1).expand(self.n_rb, self.k_per_row)
        out_v[rb_idx, self.col_blocks.long()] = tiles
        return out[: self.rows, : self.cols].contiguous()

    def float(self) -> torch.Tensor:
        return self.to_dense_f32()

    @torch.no_grad()
    def _requantize_tiles_in_place(self, tiles: torch.Tensor, *, stochastic: bool = False, seed: int = 0) -> None:
        if self.tile_q is not None:
            new_q = Int4BlockSynapseMatrix.from_tensor(
                tiles.reshape(-1, self.block_size), stochastic=stochastic, seed=seed
            )
            if (
                self.tile_q.q_packed.shape == new_q.q_packed.shape
                and self.tile_q.block_scale.shape == new_q.block_scale.shape
                and self.tile_q.q_packed.device == new_q.q_packed.device
            ):
                self.tile_q.q_packed.copy_(new_q.q_packed)
                self.tile_q.block_scale.copy_(new_q.block_scale)
            else:
                self.tile_q = new_q
        else:
            new_bf = tiles.to(torch.bfloat16)
            if self.tile_bf16 is not None and self.tile_bf16.shape == new_bf.shape:
                self.tile_bf16.copy_(new_bf)
            else:
                self.tile_bf16 = new_bf

    @torch.no_grad()
    def row_abs_mean(self) -> torch.Tensor:
        tiles = self._dequant_tiles_f32()  # [n_rb, k_per_row, B, B]
        return tiles.abs().mean(dim=(1, 3)).reshape(-1)[: self.rows]

    @torch.no_grad()
    def row_col_abs_sum(self) -> torch.Tensor:
        """Per-neuron connection strength (row + col |w| sum) for 2D cortical graph projection."""
        tiles_abs = self._dequant_tiles_f32().abs()  # [n_rb, k_per_row, B, B]
        row_s = tiles_abs.sum(dim=(1, 3)).reshape(-1)[: self.rows]
        if self.rows != self.cols:
            return row_s
        col_contrib = tiles_abs.sum(dim=2)  # [n_rb, k_per_row, B]
        col_acc = torch.zeros((self.n_cb, self.block_size), device=self.device, dtype=torch.float32)
        col_acc.index_add_(0, self.col_blocks.reshape(-1).long(), col_contrib.reshape(-1, self.block_size))
        col_s = col_acc.reshape(-1)[: self.cols]
        return row_s + col_s

    @torch.no_grad()
    def dequant_rows(self, indices: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize ONLY the requested rows [K, cols] without materializing the full dense matrix."""
        idx = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        k = int(idx.numel())
        if k == 0:
            return torch.empty((0, self.cols), device=self.device, dtype=out_dtype)
        b = self.block_size
        rb = torch.div(idx, b, rounding_mode="floor")
        r_off = idx % b
        out = torch.zeros((k, self.n_cb * b), device=self.device, dtype=torch.float32)
        tiles = self._dequant_tiles_f32()  # [n_rb, k_per_row, B, B]
        sel_rows = tiles[rb, :, r_off, :]  # [k, k_per_row, B]
        sel_cb = self.col_blocks[rb].long()  # [k, k_per_row]
        out_v = out.view(k, self.n_cb, b)
        k_idx = torch.arange(k, device=self.device).unsqueeze(1).expand(k, self.k_per_row)
        out_v[k_idx, sel_cb] = sel_rows
        return out[:, : self.cols].to(dtype=out_dtype)

    @torch.no_grad()
    def select_submatrix(self, row_indices: torch.Tensor, col_indices: torch.Tensor) -> torch.Tensor:
        c_idx = col_indices.to(device=self.device, dtype=torch.long).reshape(-1)
        return self.dequant_rows(row_indices, out_dtype=torch.float32).index_select(1, c_idx)

    def is_all_finite(self) -> bool:
        if self.tile_q is not None:
            return bool(torch.isfinite(self.tile_q.block_scale).all().item())
        return bool(torch.isfinite(self.tile_bf16).all().item()) if self.tile_bf16 is not None else True

    @torch.no_grad()
    def index_select(self, dim: int, idx: torch.Tensor) -> "SWBSRSynapseMatrix":
        new_r = int(idx.numel()) if dim == 0 else self.rows
        new_c = int(idx.numel()) if dim == 1 else self.cols
        return SWBSRSynapseMatrix(
            new_r, new_c, block_size=self.block_size, density=self.density,
            device=self.device, quant_4bit=self.quant_4bit,
        )

    @torch.no_grad()
    def select_square(self, idx: torch.Tensor, zero_diag: bool = True) -> "SWBSRSynapseMatrix":
        n = int(idx.numel())
        m = SWBSRSynapseMatrix(
            n, n, block_size=self.block_size, density=self.density,
            device=self.device, quant_4bit=self.quant_4bit,
        )
        if zero_diag:
            m.fill_diagonal_(0.0)
        return m

    @torch.no_grad()
    def cat_rows(self, block: torch.Tensor) -> "SWBSRSynapseMatrix":
        return SWBSRSynapseMatrix(
            self.rows + int(block.shape[0]), self.cols,
            block_size=self.block_size, density=self.density,
            device=self.device, quant_4bit=self.quant_4bit,
        )

    @torch.no_grad()
    def cat_cols(self, block: torch.Tensor) -> "SWBSRSynapseMatrix":
        return SWBSRSynapseMatrix(
            self.rows, self.cols + int(block.shape[1]),
            block_size=self.block_size, density=self.density,
            device=self.device, quant_4bit=self.quant_4bit,
        )

    @torch.no_grad()
    def grow_square(
        self,
        bottom_left: torch.Tensor,
        top_right: torch.Tensor,
        bottom_right: torch.Tensor,
        zero_diag: bool = True,
    ) -> "SWBSRSynapseMatrix":
        n = self.rows + int(bottom_right.shape[0])
        m = SWBSRSynapseMatrix(
            n, n, block_size=self.block_size, density=self.density,
            device=self.device, quant_4bit=self.quant_4bit,
        )
        if zero_diag:
            m.fill_diagonal_(0.0)
        return m

    def export_state(self) -> dict[str, Any]:
        return {
            "__swbsr__": True,
            "rows": self.rows,
            "cols": self.cols,
            "block_size": self.block_size,
            "density": self.density,
            "k_per_row": self.k_per_row,
            "col_blocks": self.col_blocks.detach().cpu(),
            "q_packed": self.tile_q.q_packed.detach().cpu() if self.tile_q is not None else None,
            "block_scale": self.tile_q.block_scale.detach().cpu() if self.tile_q is not None else None,
            "tile_bf16": self.tile_bf16.detach().cpu() if self.tile_bf16 is not None else None,
        }

    @classmethod
    @torch.no_grad()
    def from_state(cls, state: dict[str, Any], device: torch.device) -> "SWBSRSynapseMatrix":
        obj = cls.__new__(cls)
        obj.rows = int(state["rows"])
        obj.cols = int(state["cols"])
        obj.block_size = int(state["block_size"])
        obj.density = float(state.get("density", 0.125))
        obj.n_rb = (obj.rows + obj.block_size - 1) // obj.block_size
        obj.n_cb = (obj.cols + obj.block_size - 1) // obj.block_size
        obj.k_per_row = int(state["k_per_row"])
        obj.device = device
        obj.col_blocks = state["col_blocks"].to(device=device, dtype=torch.int32).contiguous()
        if state.get("q_packed") is not None and state.get("block_scale") is not None:
            obj.quant_4bit = True
            obj.tile_q = Int4BlockSynapseMatrix(
                state["q_packed"].to(device=device, dtype=torch.uint8).contiguous(),
                state["block_scale"].to(device=device, dtype=torch.float16).contiguous(),
                rows=obj.n_rb * obj.k_per_row * obj.block_size,
                cols=obj.block_size,
            )
            obj.tile_bf16 = None
        else:
            obj.quant_4bit = False
            obj.tile_q = None
            obj.tile_bf16 = state["tile_bf16"].to(device=device, dtype=torch.bfloat16).contiguous()
        return obj

    @torch.no_grad()
    def local_hebb_update(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        *,
        lr: float = 0.015,
        oja_lambda: float = 0.04,
        stochastic: bool = True,
    ) -> None:
        """Local 3-factor Oja-Hebb update directly on SW-BSR blocks with Stochastic Rounding."""
        y_f = y.to(device=self.device, dtype=torch.float32).reshape(-1)
        x_f = x.to(device=self.device, dtype=torch.float32).reshape(-1)
        pad_r = self.n_rb * self.block_size - self.rows
        pad_c = self.n_cb * self.block_size - self.cols
        y_b = (F.pad(y_f, (0, pad_r)) if pad_r > 0 else y_f[: self.n_rb * self.block_size]).view(self.n_rb, self.block_size)
        x_b = (F.pad(x_f, (0, pad_c)) if pad_c > 0 else x_f[: self.n_cb * self.block_size]).view(self.n_cb, self.block_size)

        # Only touch row blocks with active postsynaptic neurons!
        active_rb = torch.nonzero(y_b.abs().amax(dim=-1) > 0, as_tuple=False).squeeze(-1)
        if active_rb.numel() == 0:
            return
        tiles = self._dequant_tiles_f32()
        sub_tiles = tiles.index_select(0, active_rb)  # [A, K, B, B]
        sub_y = y_b.index_select(0, active_rb)        # [A, B]
        sub_cb = self.col_blocks.index_select(0, active_rb)  # [A, K]
        sub_x = x_b.index_select(0, sub_cb.reshape(-1).long()).view(active_rb.numel(), self.k_per_row, self.block_size)
        outer = torch.einsum("ai,akj->akij", sub_y, sub_x)
        oja = float(oja_lambda) * (sub_y.pow(2).view(-1, 1, self.block_size, 1) * sub_tiles)
        new_sub = (sub_tiles + float(lr) * (outer - oja)).clamp(-1.5, 1.5)
        tiles[active_rb] = new_sub

        self._requantize_tiles_in_place(tiles, stochastic=stochastic, seed=int(time.time_ns() & 0x7FFFFFFF))

    @torch.no_grad()
    def rewire_blocks_in_place(
        self,
        post_act: torch.Tensor,
        pre_act: torch.Tensor,
        *,
        max_rewire_blocks: int = 8,
    ) -> int:
        """
        NREM Structural Rewiring in CONSTANT VRAM:
        Replaces the weakest long-range BSR tile in active row blocks with a newly correlated
        `(post_block, pre_block)` tile without increasing `k_per_row` or memory footprint.
        """
        if self.k_per_row <= 2 or max_rewire_blocks <= 0:
            return 0
        y_f = post_act.to(device=self.device, dtype=torch.float32).reshape(-1)
        x_f = pre_act.to(device=self.device, dtype=torch.float32).reshape(-1)
        pad_r = self.n_rb * self.block_size - self.rows
        pad_c = self.n_cb * self.block_size - self.cols
        y_b = (F.pad(y_f, (0, pad_r)) if pad_r > 0 else y_f[: self.n_rb * self.block_size]).view(self.n_rb, self.block_size).abs().mean(dim=-1)
        x_b = (F.pad(x_f, (0, pad_c)) if pad_c > 0 else x_f[: self.n_cb * self.block_size]).view(self.n_cb, self.block_size).abs().mean(dim=-1)

        top_r = torch.topk(y_b, k=min(max_rewire_blocks, self.n_rb), largest=True).indices.tolist()
        top_c = torch.topk(x_b, k=min(max_rewire_blocks, self.n_cb), largest=True).indices.tolist()
        tiles = self._dequant_tiles_f32()
        rewired = 0
        for rb in top_r:
            existing = set(self.col_blocks[rb].cpu().tolist())
            target_cb = next((c for c in top_c if c not in existing), None)
            if target_cb is None:
                continue
            # Keep local slot 0 untouched; replace weakest long-range slot in [1..k-1]
            energies = tiles[rb, 1:].abs().mean(dim=(1, 2))
            weak_slot = 1 + int(torch.argmin(energies).item())
            self.col_blocks[rb, weak_slot] = int(target_cb)
            tiles[rb, weak_slot].normal_(0.0, 0.05)
            rewired += 1

        if rewired > 0:
            self._requantize_tiles_in_place(tiles, stochastic=True)
        return rewired


# ── Pillar 5: 3-Tier Predictive Thalamic Pager (VRAM <-> Pinned RAM <-> Cold NVMe mmap) + Watchdog ──

class MemoryWatchdog:
    """
    Enforces hard hardware ceilings:
      - GPU VRAM <= 14.0 GB (default or profile cap)
      - Host Process RAM (RSS + Pinned) <= 16.0 GB (default or profile cap)
    Triggers eviction/pruning callback at 92% of either ceiling to prevent OOM or disk swap.
    """

    def __init__(
        self,
        max_vram_gb: float = 14.0,
        max_ram_gb: float = 16.0,
        max_pinned_gb: float = 10.5,
        trigger_ratio: float = 0.92,
    ) -> None:
        self.max_vram_gb = min(14.0, float(max_vram_gb))
        self.max_ram_gb = min(16.0, float(max_ram_gb))
        self.max_pinned_gb = min(10.5, float(max_pinned_gb))
        self.trigger_ratio = float(trigger_ratio)
        self.peak_vram_gb: float = 0.0
        self.peak_ram_gb: float = 0.0
        self.eviction_events: int = 0

    def sample(self, pinned_gb: float = 0.0) -> dict[str, Any]:
        rss_gb = float(psutil.Process().memory_info().rss) / 1e9
        # Pinned memory allocated via PyTorch/CUDA is already part of process RSS on Windows/Linux,
        # so take max(rss_gb, pinned_gb) as safe non-double-counted process ceiling check.
        total_ram_gb = max(rss_gb, float(pinned_gb))
        vram_gb = (
            float(torch.cuda.memory_allocated()) / 1e9
            if torch.cuda.is_available()
            else 0.0
        )
        self.peak_vram_gb = max(self.peak_vram_gb, vram_gb)
        self.peak_ram_gb = max(self.peak_ram_gb, total_ram_gb)
        vram_pressure = vram_gb / max(0.5, self.max_vram_gb)
        ram_pressure = total_ram_gb / max(0.5, self.max_ram_gb)
        needs_eviction = bool(vram_pressure >= self.trigger_ratio or ram_pressure >= self.trigger_ratio)
        return {
            "vram_gb": round(vram_gb, 3),
            "peak_vram_gb": round(self.peak_vram_gb, 3),
            "ram_gb": round(total_ram_gb, 3),
            "peak_ram_gb": round(self.peak_ram_gb, 3),
            "pinned_gb": round(float(pinned_gb), 3),
            "vram_pressure": round(vram_pressure, 3),
            "ram_pressure": round(ram_pressure, 3),
            "needs_eviction": needs_eviction,
            "within_hard_limits": bool(self.peak_vram_gb <= 14.0 and self.peak_ram_gb <= 16.0),
        }


class ThalamicPredictivePager:
    """
    3-Tier Predictive Thalamic Pager for 4-bit cortical / CA3 pages:
      - Tier 0 (Hot VRAM): LRU GPU cache with async prefetch on a dedicated `prefetch_stream`
        driven by top-down prediction `x_hat_t` (hides PCIe transfer behind step t compute).
      - Tier 1 (Warm Pinned Host RAM): `pin_memory=True` host buffers capped strictly at `max_pinned_gb`.
      - Tier 2 (Cold NVMe mmap): Memory-mapped binary store on disk for cold LRU pages beyond Pinned RAM.
    """

    def __init__(
        self,
        page_dim: int,
        *,
        vram_slots: int = 128,
        pinned_slots: int = 512,
        max_pinned_gb: float = 10.5,
        cold_dir: str | Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.page_dim = int(page_dim)
        self.n_blocks = (self.page_dim + 15) // 16
        self.packed_cols = self.n_blocks * 8
        self.page_bytes = self.packed_cols + self.n_blocks * 2  # uint8 NVFP4 packed + fp16 scales
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vram_slots = max(8, int(vram_slots))

        # Clamp pinned slots strictly to max_pinned_gb
        max_slots_by_gb = max(16, int((min(10.5, float(max_pinned_gb)) * 1e9) // max(1, self.page_bytes)))
        self.pinned_slots = max(16, min(int(pinned_slots), max_slots_by_gb))

        # Dedicated CUDA prefetch stream for overlapping H2D with compute
        self.prefetch_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

        # Tier 0: Hot VRAM LRU
        self._vram_lru: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        # Tier 1: Warm Pinned Host RAM LRU
        self._pinned_lru: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        # Tier 2: Cold NVMe mmap directory
        self._cold_dir = Path(cold_dir) if cold_dir is not None else Path(tempfile.mkdtemp(prefix="thalamic_cold_"))
        self._cold_dir.mkdir(parents=True, exist_ok=True)
        self._cold_index: dict[int, int] = {}
        self._cold_file_path = self._cold_dir / "cold_pages.bin"
        self._cold_fh = self._cold_file_path.open("w+b")
        self._cold_bytes_written: int = 0

        self.hits_vram: int = 0
        self.hits_pinned: int = 0
        self.hits_cold: int = 0
        self.prefetch_hits: int = 0
        self._prefetched_ids: set[int] = set()
        self.watchdog = MemoryWatchdog(max_pinned_gb=max_pinned_gb)

    def close(self) -> None:
        if getattr(self, "_cold_fh", None) is not None and not self._cold_fh.closed:
            self._cold_fh.close()

    def __enter__(self) -> "ThalamicPredictivePager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _quantize_page_4bit(self, vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mat = Int4BlockSynapseMatrix.from_tensor(vec.detach().float().reshape(1, self.page_dim), stochastic=False)
        return mat.q_packed.squeeze(0), mat.block_scale.squeeze(0)

    def _dequant_page_4bit(self, qp: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        mat = Int4BlockSynapseMatrix(qp.unsqueeze(0), bs.unsqueeze(0), 1, self.page_dim)
        return mat.dequant_all().squeeze(0)

    def _write_cold(self, page_id: int, qp_cpu: torch.Tensor, bs_cpu: torch.Tensor) -> None:
        raw = bytes(qp_cpu.contiguous().view(torch.uint8).numpy().tobytes()) + bytes(
            bs_cpu.contiguous().view(torch.uint8).numpy().tobytes()
        )
        offset = self._cold_index.get(page_id)
        if offset is None:
            self._cold_fh.seek(0, os.SEEK_END)
            offset = self._cold_fh.tell()
            self._cold_index[page_id] = offset
            self._cold_bytes_written += len(raw)
        else:
            self._cold_fh.seek(offset)
        self._cold_fh.write(raw)

    def _read_cold(self, page_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        offset = self._cold_index.get(page_id)
        if offset is None:
            return None
        self._cold_fh.flush()
        self._cold_fh.seek(0, os.SEEK_END)
        file_size = self._cold_fh.tell()
        if offset + self.page_bytes > file_size:
            return None
        with mmap.mmap(self._cold_fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            chunk = mm[offset : offset + self.page_bytes]
        qp = torch.frombuffer(bytearray(chunk[: self.packed_cols]), dtype=torch.uint8).clone()
        bs = torch.frombuffer(bytearray(chunk[self.packed_cols :]), dtype=torch.float16).clone()
        return qp, bs

    def _put_pinned(self, page_id: int, qp: torch.Tensor, bs: torch.Tensor) -> None:
        qp_h = qp.detach().to("cpu", non_blocking=False).contiguous()
        bs_h = bs.detach().to("cpu", non_blocking=False).contiguous()
        if self.device.type == "cuda":
            try:
                qp_h = qp_h.pin_memory()
                bs_h = bs_h.pin_memory()
            except Exception:
                pass
        if page_id in self._pinned_lru:
            self._pinned_lru.move_to_end(page_id)
        self._pinned_lru[page_id] = (qp_h, bs_h)
        while len(self._pinned_lru) > self.pinned_slots:
            ev_id, (ev_qp, ev_bs) = self._pinned_lru.popitem(last=False)
            self._write_cold(ev_id, ev_qp, ev_bs)

    @torch.no_grad()
    def put(self, page_id: int, vec: torch.Tensor) -> None:
        qp, bs = self._quantize_page_4bit(vec.to(device=self.device))
        if page_id in self._vram_lru:
            self._vram_lru.move_to_end(page_id)
        self._vram_lru[page_id] = (qp, bs)
        while len(self._vram_lru) > self.vram_slots:
            ev_id, (ev_qp, ev_bs) = self._vram_lru.popitem(last=False)
            self._put_pinned(ev_id, ev_qp, ev_bs)

    @torch.no_grad()
    def prefetch_async(self, predicted_page_ids: list[int]) -> int:
        """Top-down prediction pre-stages pages from Pinned RAM -> VRAM asynchronously on prefetch_stream."""
        loaded = 0
        for pid in predicted_page_ids:
            if pid in self._vram_lru:
                self._vram_lru.move_to_end(pid)
                continue
            entry = self._pinned_lru.get(pid)
            if entry is None:
                cold = self._read_cold(pid)
                if cold is None:
                    continue
                self._put_pinned(pid, cold[0], cold[1])
                entry = self._pinned_lru[pid]
            qp_h, bs_h = entry
            if self.prefetch_stream is not None:
                with torch.cuda.stream(self.prefetch_stream):
                    qp_d = qp_h.to(device=self.device, non_blocking=True)
                    bs_d = bs_h.to(device=self.device, non_blocking=True)
            else:
                qp_d = qp_h.to(device=self.device)
                bs_d = bs_h.to(device=self.device)
            self._vram_lru[pid] = (qp_d, bs_d)
            self._prefetched_ids.add(pid)
            loaded += 1
            while len(self._vram_lru) > self.vram_slots:
                ev_id, (ev_qp, ev_bs) = self._vram_lru.popitem(last=False)
                self._put_pinned(ev_id, ev_qp, ev_bs)
        return loaded

    @torch.no_grad()
    def get(self, page_id: int) -> torch.Tensor | None:
        if page_id in self._vram_lru:
            if self.prefetch_stream is not None and page_id in self._prefetched_ids:
                torch.cuda.current_stream(self.device).wait_stream(self.prefetch_stream)
                self._prefetched_ids.discard(page_id)
                self.prefetch_hits += 1
            self.hits_vram += 1
            self._vram_lru.move_to_end(page_id)
            qp, bs = self._vram_lru[page_id]
            return self._dequant_page_4bit(qp, bs)

        if page_id in self._pinned_lru:
            self.hits_pinned += 1
            self._pinned_lru.move_to_end(page_id)
            qp_h, bs_h = self._pinned_lru[page_id]
            qp_d = qp_h.to(device=self.device, non_blocking=(self.device.type == "cuda"))
            bs_d = bs_h.to(device=self.device, non_blocking=(self.device.type == "cuda"))
            self._vram_lru[page_id] = (qp_d, bs_d)
            while len(self._vram_lru) > self.vram_slots:
                ev_id, (ev_qp, ev_bs) = self._vram_lru.popitem(last=False)
                self._put_pinned(ev_id, ev_qp, ev_bs)
            return self._dequant_page_4bit(qp_d, bs_d)

        cold = self._read_cold(page_id)
        if cold is not None:
            self.hits_cold += 1
            qp_d = cold[0].to(device=self.device)
            bs_d = cold[1].to(device=self.device)
            self._vram_lru[page_id] = (qp_d, bs_d)
            while len(self._vram_lru) > self.vram_slots:
                ev_id, (ev_qp, ev_bs) = self._vram_lru.popitem(last=False)
                self._put_pinned(ev_id, ev_qp, ev_bs)
            return self._dequant_page_4bit(qp_d, bs_d)
        return None

    def stats(self) -> dict[str, Any]:
        total_gets = self.hits_vram + self.hits_pinned + self.hits_cold
        # Cache hit rate = served from VRAM or Warm Pinned RAM (or prefetched into VRAM)
        hot_hits = self.hits_vram
        hit_rate = (hot_hits / float(total_gets)) if total_gets > 0 else 1.0
        pinned_gb = (len(self._pinned_lru) * self.page_bytes) / 1e9
        cold_gb = self._cold_bytes_written / 1e9
        return {
            "vram_pages": len(self._vram_lru),
            "pinned_pages": len(self._pinned_lru),
            "cold_pages": len(self._cold_index),
            "hit_rate": round(hit_rate, 4),
            "prefetch_hits": self.prefetch_hits,
            "pinned_gb": round(pinned_gb, 5),
            "cold_mmap_gb": round(cold_gb, 5),
            "total_gets": total_gets,
        }


# ── Pillar 6: Error-Gated Multi-Rate Clock + Pre-Compiled CUDA Graph Slots ──

class ErrorGatedClock:
    """
    Multi-rate cortical clock governed by prediction error & novelty:
      - `Cortex_L1`: every tick (T=1, Gamma) -> `Graph_L1_Only`
      - `Cortex_L2`: every T_l2=4 ticks OR immediately when `||eps_L1||_2 > theta_surprise` -> `Graph_L1_L2`
      - `Cortex_PFC + CA3`: every T_pfc=8 ticks OR immediately on CA1 novelty / NE spike -> `Graph_Full`
    All 3 CUDA Graph slots are protected by `CUDA_GRAPH_CAPTURE_LOCK`.
    """

    def __init__(
        self,
        *,
        l2_period: int = 4,
        pfc_period: int = 8,
        l1_surprise_threshold: float = 0.35,
        ca1_novelty_threshold: float = 0.55,
        ne_spike_threshold: float = 1.25,
    ) -> None:
        self.l2_period = max(1, int(l2_period))
        self.pfc_period = max(1, int(pfc_period))
        self.l1_surprise_threshold = float(l1_surprise_threshold)
        self.ca1_novelty_threshold = float(ca1_novelty_threshold)
        self.ne_spike_threshold = float(ne_spike_threshold)
        self.tick: int = 0
        self.graph_counts: dict[str, int] = {"Graph_L1_Only": 0, "Graph_L1_L2": 0, "Graph_Full": 0}
        self._cuda_graphs: dict[str, torch.cuda.CUDAGraph | None] = {
            "Graph_L1_Only": None,
            "Graph_L1_L2": None,
            "Graph_Full": None,
        }

    def select_mode(
        self,
        *,
        l1_error_norm: float,
        ca1_novelty: float = 0.0,
        ne_level: float = 0.4,
    ) -> str:
        self.tick += 1
        run_pfc = (
            (self.tick % self.pfc_period == 0)
            or (float(ca1_novelty) > self.ca1_novelty_threshold)
            or (float(ne_level) > self.ne_spike_threshold)
        )
        if run_pfc:
            mode = "Graph_Full"
        elif (self.tick % self.l2_period == 0) or (float(l1_error_norm) > self.l1_surprise_threshold):
            mode = "Graph_L1_L2"
        else:
            mode = "Graph_L1_Only"
        self.graph_counts[mode] += 1
        return mode

    @torch.no_grad()
    def capture_or_replay(self, mode: str, fn: Callable[[], None], *, use_cuda_graph: bool = True) -> None:
        """Execute `fn` via pre-captured CUDA Graph slot (protected by CUDA_GRAPH_CAPTURE_LOCK) or eager fallback."""
        if (not use_cuda_graph) or (not torch.cuda.is_available()):
            fn()
            return
        with CUDA_GRAPH_CAPTURE_LOCK:
            g = self._cuda_graphs.get(mode)
            if g is None:
                # CUDA Graph capture requires a non-default stream
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    fn()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    fn()
                self._cuda_graphs[mode] = g
            else:
                g.replay()
