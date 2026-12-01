"""Persistent two-compartment cortical dynamics (AdLIF + Dale's Law + STP), evaluated without autograd."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from . import cuda_ops


def inhibitory_neurons(
    size: int, device: torch.device, count: int | None = None
) -> torch.Tensor:
    indices = torch.arange(size + 1, device=device)
    count = size - round(size * 0.8) if count is None else count
    return (indices * count // size).diff().bool()


class CorticalMicrocircuit(nn.Module):
    """
    Two-compartment AdLIF cortical population with Dale's Law (80% E / 20% I GABA),
    dendritic coincidence (`I_basal * (1 + beta * sigmoid(I_apical))`), homeostatic
    firing-rate thresholds (2-5% SDR), and Tsodyks-Markram presynaptic STP `(u, x)`.

    Membrane dynamics (strictly under @torch.no_grad()):
        tau_m * dV/dt = -(V - V_rest) + gain * I_basal * (1 + beta * sigmoid(I_apical))
                        - I_inh + I_rec - a
    """

    def __init__(
        self,
        size: int,
        device: torch.device,
        target_rate: float = 0.04,
        inhibitory: torch.Tensor | None = None,
        tau_m: float = 5.0,
        v_rest: float = 0.0,
        apical_beta: float = 0.5,
        stp_u0: float = 0.25,
    ):
        super().__init__()
        if size < 5 or not 0.02 <= target_rate <= 0.05:
            raise ValueError("Expected at least five neurons and a target rate of 2–5%")
        self.size = int(size)
        self.target_rate = float(target_rate)
        self.tau_m = max(1.0, float(tau_m))
        self.dt_over_tau = 1.0 / self.tau_m
        self.v_rest = float(v_rest)
        self.apical_beta = float(apical_beta)
        self.stp_u0 = float(stp_u0)

        # Interleave inhibitory cells so local recurrence reaches both E and I types (80/20 Dale's Law).
        if inhibitory is None:
            inhibitory = inhibitory_neurons(size, device)
        self.register_buffer("inhibitory_mask", inhibitory.to(device=device, dtype=torch.bool), persistent=False)
        self.register_buffer(
            "outgoing_weight", torch.where(self.inhibitory_mask, -0.60, 0.15), persistent=False
        )
        for name, initial in (
            ("voltage", self.v_rest),
            ("adaptation", 0.0),
            ("threshold", 0.5),
            ("refractory", 0.0),
            ("rate", self.target_rate),
            ("resources", 1.0),
            ("utilization", self.stp_u0),
            ("release", 0.0),
        ):
            self.register_buffer(name, torch.full((size,), initial, device=device, dtype=torch.float32))
        self.register_buffer("_prev_release", torch.zeros((size,), device=device, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def reset_adaptation(self, factor: float = 0.35) -> None:
        """Phasic NE context-switch reset or NREM sleep recovery of firing-rate adaptation."""
        f = max(0.0, min(1.0, float(factor)))
        self.adaptation.mul_(f)

    @torch.no_grad()
    def sanitize_state(self) -> int:
        """Repair any non-finite (NaN/Inf) entries in AdLIF/STP buffers so neurons can never stay permanently DEAD."""
        bad_v = ~torch.isfinite(self.voltage)
        n_bad = int(bad_v.sum().item())
        if n_bad > 0:
            self.voltage.copy_(torch.where(bad_v, torch.full_like(self.voltage, self.v_rest), self.voltage))
        self.adaptation.copy_(torch.nan_to_num(self.adaptation, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 2.0))
        self.threshold.copy_(torch.nan_to_num(self.threshold, nan=0.35, posinf=4.0, neginf=0.03).clamp_(0.03, 4.0))
        self.refractory.copy_(torch.nan_to_num(self.refractory, nan=0.0, posinf=2.0, neginf=0.0).clamp_(0.0, 5.0))
        self.rate.copy_(torch.nan_to_num(self.rate, nan=self.target_rate, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0))
        self.resources.copy_(torch.nan_to_num(self.resources, nan=1.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0))
        self.utilization.copy_(torch.nan_to_num(self.utilization, nan=self.stp_u0, posinf=1.0, neginf=self.stp_u0).clamp_(0.0, 1.0))
        self.release.copy_(torch.nan_to_num(self.release, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0))
        self._prev_release.copy_(torch.nan_to_num(self._prev_release, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0))
        # If a large fraction of voltages was poisoned (e.g., from a legacy checkpoint), re-seed healthy homeostasis
        if n_bad > max(4, self.size // 10) or float(self.rate.mean().item()) < 0.005:
            self.threshold.clamp_(0.08, 0.45)
            self.voltage.copy_(0.55 * self.threshold * torch.rand_like(self.voltage))
            self.rate.fill_(self.target_rate)
            self.adaptation.zero_()
            self.refractory.zero_()
        return n_bad

    @torch.no_grad()
    def reset_sleep_state(self) -> None:
        """Full NREM physiological recovery of adaptation and synaptic STP vesicle pools."""
        self.adaptation.zero_()
        self.resources.fill_(1.0)
        self.utilization.fill_(self.stp_u0)
        self.refractory.zero_()
        self.sanitize_state()

    @torch.no_grad()
    def forward(
        self,
        basal: torch.Tensor,
        apical: torch.Tensor,
        inh_current: torch.Tensor | None = None,
        gain: float = 1.0,
    ) -> torch.Tensor:
        g = max(0.25, min(3.0, float(gain)))
        # CUDA-Graph-safe zero-sync NaN guards on membrane & inputs
        basal_s = torch.nan_to_num(basal, nan=0.0, posinf=2.0, neginf=-2.0)
        apical_s = torch.nan_to_num(apical, nan=0.0, posinf=2.0, neginf=-2.0)
        if self.voltage.device.type == "cuda" and cuda_ops.HAS_CUDA_EXT:
            self.voltage.copy_(torch.nan_to_num(self.voltage, nan=self.v_rest, posinf=self.v_rest, neginf=self.v_rest))
            self._prev_release.copy_(self.release)
            cuda_ops.adlif_stp_step_cuda(
                basal_s,
                apical_s,
                inh_current,
                self.outgoing_weight,
                self._prev_release,
                self.voltage,
                self.adaptation,
                self.threshold,
                self.refractory,
                self.rate,
                self.resources,
                self.utilization,
                self.release,
                self.dt_over_tau,
                self.v_rest,
                self.apical_beta,
                self.target_rate,
                self.stp_u0,
                g,
            )
            return self.release.clone()

        # Fixed local lateral connections honoring Dale's Law: E (>0), GABA I (<0)
        self.voltage.copy_(torch.nan_to_num(self.voltage, nan=self.v_rest, posinf=self.v_rest, neginf=self.v_rest))
        signed = self.release * self.outgoing_weight
        recurrent = signed.roll(1) + signed.roll(2)
        current = g * basal_s * (1.0 + self.apical_beta * apical_s.sigmoid()) + recurrent
        if inh_current is not None:
            current = current - inh_current
        self.voltage.add_(self.dt_over_tau * (-(self.voltage - self.v_rest) + current - self.adaptation))
        available = self.refractory == 0
        spike = available & (self.voltage >= self.threshold)
        self.voltage.masked_fill_(spike | ~available, self.v_rest)
        self.refractory.sub_(1).clamp_min_(0).masked_fill_(spike, 2)
        self.adaptation.mul_(0.98).add_(spike, alpha=0.08)
        self.rate.lerp_(spike.float(), 0.01)
        self.threshold.add_(self.rate - self.target_rate, alpha=0.04).clamp_(0.03, 4.0)

        # Tsodyks-Markram presynaptic STP: facilitation u(t) & vesicle depletion x(t)
        self.utilization.lerp_(torch.full_like(self.utilization, self.stp_u0), 0.02)
        self.utilization.add_(self.stp_u0 * spike * (1.0 - self.utilization))
        self.resources.lerp_(torch.ones_like(self.resources), 0.01)
        self.release.copy_(spike * self.utilization * self.resources)
        self.resources.sub_(self.release).clamp_min_(0.0)
        return self.release.clone()

    @torch.no_grad()
    def telemetry(self) -> dict[str, Any]:
        """Instantaneous and smoothed firing telemetry with DEAD (<0.5%) / EPILEPSY (>15%) alarms."""
        active = self.release > 0
        inst_rate = float(active.float().mean().item())
        ema_rate = float(self.rate.mean().item())
        inh = self.inhibitory_mask
        e_rate = float(active[~inh].float().mean().item()) if bool((~inh).any()) else 0.0
        i_rate = float(active[inh].float().mean().item()) if bool(inh.any()) else 0.0
        # Use smoothed per-population EMA firing rates for stable E/I balance (avoids 48x spikes when 0 I-cells fire in 1 tick)
        e_ema = float(self.rate[~inh].mean().item()) if bool((~inh).any()) else 0.0
        i_ema = float(self.rate[inh].mean().item()) if bool(inh.any()) else 0.0
        ei_ratio = (e_ema / max(1e-4, i_ema)) if (e_ema > 1e-4 or i_ema > 1e-4) else 1.0
        alarm = "OK"
        if ema_rate < 0.005:
            alarm = "DEAD"
        elif ema_rate > 0.15:
            alarm = "EPILEPSY"
        return {
            "neurons": self.size,
            "firing_rate": round(ema_rate, 4),
            "instant_rate": round(inst_rate, 4),
            "sparsity_pct": round(ema_rate * 100.0, 2),
            "e_rate": round(e_rate, 4),
            "i_rate": round(i_rate, 4),
            "ei_ratio": round(ei_ratio, 3),
            "mean_adaptation": round(float(self.adaptation.mean().item()), 4),
            "mean_stp_resources": round(float(self.resources.mean().item()), 4),
            "mean_stp_utilization": round(float(self.utilization.mean().item()), 4),
            "alarm": alarm,
        }
