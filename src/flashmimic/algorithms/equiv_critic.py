"""Opt-in Z2 reflection-equivariant Critic (Hadamard paired_1x) & FrozenEmbed d_state pruning.

Strictly default-off. Provides two composable, mathematically verified speedups:

1. **First-layer ``[state, action] @ W`` actor-grad pruning** (``FrozenEmbed`` + ``SplitStateActionEmbedder``):
   Runs a single dense forward ``bmm(cat(z_s, z_a), W^T)`` during ``training=False`` (actor updates)
   while its custom ``autograd.Function`` backward computes ONLY ``d_action = d_y @ W_a`` (29-D)
   and completely eliminates ``d_state = d_y @ W_s`` (2043-D -> 98.6% smaller input-gradient GEMM),
   achieving exact ``0.0`` forward and ``d_action`` parity with dense concatenation.

2. **Exact Z2 reflection-equivariant Critic** (``PairedEquivDoubleCritic``):
   - Single-pass 2D orthogonal Z2 Even-Odd projection ``(s, a) -> (e, o)`` BEFORE ensemble expansion.
   - **Per-Q Parity BatchNorm**: ordinary ``EnsembleUnitBatchNorm`` on even features and zero-mean
     ``EnsembleOddUnitBatchNorm`` (``var = mean(x^2)``, gain only, no bias) on odd features —
     exact ``BN(Mz) == M(BN(z))`` in both ``training=True`` and ``training=False`` with zero ``2B``
     orbit doubling or redundant ``index_select`` copies.
   - Hadamard block-circulant hidden layers (``EnsemblePairedBlockLinear``) using a single batched
     ``2*E`` ``bmm`` + zero-copy 4D pooled shared-half BatchNorm (``EnsemblePairedBatchNorm``):
     halving hidden GEMM FLOPs and parameters with exact ``swap_halves`` equivariance through ``ReLU``.
   - Orthonormal even-half invariant readout (``EnsemblePairedEvenRMSNorm``):
     projects normalized ``[u, v] -> (u + v) / sqrt(2)`` of width ``H / 2`` into the standard
     ``EnsembleVectorCategoricalValue`` head, halving head FLOPs and guaranteeing ``Q(Ms, Ma) == Q(s, a)``.
"""

from __future__ import annotations

import copy
import math
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from unilab.rl.algos.flash_sac.layers import (
    EnsembleCategoricalValue,
    EnsembleUnitBatchNorm,
    EnsembleUnitLinear,
    EnsembleUnitRMSNorm,
)


class FrozenEmbed(torch.autograd.Function):
    """Single-bmm forward ``[z_s, z_a] @ W^T`` with action-only backward ``d_a = dy @ W_a``.

    Eliminates 98.6% (``2043/2072``) of the first-layer input-gradient GEMM during frozen-critic
    actor updates while preserving exact ``0.0`` forward and ``d_action`` numerical parity.
    """

    @staticmethod
    def forward(
        ctx: Any,
        state: torch.Tensor,
        action: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        # state: (E, B, D_s) detached; action: (E, B, D_a) requires_grad; weight: (E, H, D_s + D_a) detached
        d_s = int(state.shape[-1])
        ctx.save_for_backward(weight[..., d_s:])
        return torch.bmm(torch.cat((state, action), dim=-1), weight.transpose(1, 2))

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[None, torch.Tensor, None]:
        (w_a,) = ctx.saved_tensors
        return None, torch.bmm(dy.to(w_a.dtype), w_a), None


def _swap_halves(x: torch.Tensor) -> torch.Tensor:
    u, v = x.chunk(2, dim=-1)
    return torch.cat((v, u), dim=-1)


def _involution_even_odd_indices(
    perm: list[int], sign: list[float]
) -> tuple[list[int], list[int], list[int], list[int], list[float]]:
    """Decompose a signed involution ``(perm, sign)`` into self-even, self-odd, and swapped pairs."""
    n = len(perm)
    if len(sign) != n:
        raise ValueError(f"perm length {n} != sign length {len(sign)}")
    self_even: list[int] = []
    self_odd: list[int] = []
    pair_i: list[int] = []
    pair_j: list[int] = []
    pair_sign: list[float] = []
    for i in range(n):
        j = int(perm[i])
        s = float(sign[i])
        if j < 0 or j >= n or int(perm[j]) != i or abs(float(sign[j]) - s) > 1e-6 or abs(abs(s) - 1.0) > 1e-6:
            raise ValueError(f"Not a valid signed involution at index {i}: perm={j}, sign={s}")
        if j == i:
            if s > 0.0:
                self_even.append(i)
            else:
                self_odd.append(i)
        elif i < j:
            pair_i.append(i)
            pair_j.append(j)
            pair_sign.append(s)
    return self_even, self_odd, pair_i, pair_j, pair_sign


def _project_even_odd(
    x: torch.Tensor,
    self_even: torch.Tensor,
    self_odd: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_sign: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal Z2 transform ``x -> (x_even, x_odd)`` preserving exact L2 norm."""
    inv_sqrt2 = math.sqrt(0.5)
    parts_e: list[torch.Tensor] = []
    parts_o: list[torch.Tensor] = []
    if self_even.numel() > 0:
        parts_e.append(x.index_select(-1, self_even))
    if pair_i.numel() > 0:
        xi = x.index_select(-1, pair_i)
        xj = x.index_select(-1, pair_j)
        s = pair_sign.to(dtype=x.dtype)
        parts_e.append((xi + xj * s) * inv_sqrt2)
        parts_o.append((xi - xj * s) * inv_sqrt2)
    if self_odd.numel() > 0:
        parts_o.append(x.index_select(-1, self_odd))
    xe = torch.cat(parts_e, dim=-1) if len(parts_e) > 1 else (parts_e[0] if parts_e else x[..., :0])
    xo = torch.cat(parts_o, dim=-1) if len(parts_o) > 1 else (parts_o[0] if parts_o else x[..., :0])
    return xe, xo


class SplitStateActionEmbedder(nn.Module):
    """Drop-in ``EnsembleEmbedder`` using ``FrozenEmbed`` to prune ``d_state`` in actor update.

    Preserves exact parameter shapes/names (``norm``, ``w``) and exact ``0.0`` forward/backward
    parity for ``d_action`` and ``d_weight``, while skipping ``d_state`` (``2043/2072 = 98.6%``)
    during frozen-critic actor updates.
    """

    def __init__(
        self,
        num_ensemble: int,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        input_dim = self.obs_dim + self.action_dim
        self.norm = EnsembleUnitBatchNorm(num_ensemble, input_dim)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim)

    def forward_split(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
    ) -> torch.Tensor:
        num_qs = int(self.w.weight.shape[0])
        if training:
            x = torch.cat((observations, actions), dim=-1)
            x = x.unsqueeze(0).expand(num_qs, -1, -1)
            return cast(torch.Tensor, self.w(self.norm(x, training=True)))

        d_s = self.obs_dim
        s = observations.detach().unsqueeze(0).expand(num_qs, -1, -1)
        a = actions.unsqueeze(0).expand(num_qs, -1, -1)
        bn = self.norm
        rm_s = bn.running_mean[:, :d_s].unsqueeze(1)
        rv_s = bn.running_var[:, :d_s].unsqueeze(1)
        w_s = bn.weight[:, :d_s].unsqueeze(1)
        b_s = bn.bias[:, :d_s].unsqueeze(1)
        rm_a = bn.running_mean[:, d_s:].unsqueeze(1)
        rv_a = bn.running_var[:, d_s:].unsqueeze(1)
        w_a = bn.weight[:, d_s:].unsqueeze(1)
        b_a = bn.bias[:, d_s:].unsqueeze(1)

        s_norm = (s - rm_s) * torch.rsqrt(rv_s + bn.eps) * w_s + b_s
        a_norm = (a - rm_a) * torch.rsqrt(rv_a + bn.eps) * w_a + b_a
        wt = self.w.weight
        # Use FrozenEmbed when critic weights are frozen (actor update) for 0-error d_state pruning.
        if actions.requires_grad and not wt.requires_grad:
            mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else wt.dtype
            return cast(
                torch.Tensor,
                FrozenEmbed.apply(
                    s_norm.detach().to(mm_dtype),
                    a_norm.to(mm_dtype),
                    wt.detach().to(mm_dtype),
                ),
            )
        return torch.bmm(torch.cat((s_norm, a_norm), dim=-1), wt.transpose(1, 2))

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class EnsembleOddUnitBatchNorm(nn.Module):
    """Zero-mean Z2-odd per-Q BatchNorm: ``var = mean(x^2)``, gain only, no shift/bias.

    Satisfies ``BN(-x) == -BN(x)`` identically in both ``training=True`` and ``training=False``
    with zero extra memory copies and exact ``UnitBatchNorm`` gain norm ``sqrt(D)``.
    """

    def __init__(
        self,
        num_ensemble: int,
        num_features: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_ensemble = int(num_ensemble)
        self.num_features = int(num_features)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_ensemble, self.num_features))
        self.register_buffer("running_var", torch.ones(self.num_ensemble, self.num_features))

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = math.sqrt(float(self.num_features))
        norm = torch.linalg.vector_norm(self.weight, dim=-1, keepdim=True).clamp_min(1e-8)
        self.weight.mul_(scale / norm)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        if training:
            var = (x * x).mean(dim=1, keepdim=True)
            with torch.no_grad():
                self.running_var.lerp_(var.squeeze(1).float(), self.momentum)
            return x * torch.rsqrt(var + self.eps) * self.weight.unsqueeze(1)
        return x * torch.rsqrt(self.running_var.unsqueeze(1) + self.eps) * self.weight.unsqueeze(1)

    def forward_slice_eval(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor:
        rv = self.running_var[:, start:end].unsqueeze(1)
        w = self.weight[:, start:end].unsqueeze(1)
        return x * torch.rsqrt(rv + self.eps) * w


class PairedEquivSplitEmbedder(nn.Module):
    """Exact Z2 even-odd input embedder: 0.5x FLOPs, Per-Q Parity BN, and FrozenEmbed d_state pruning.

    Projects 2D ``(observations, actions)`` ONCE into orthogonal ``(even, odd)`` subspaces before
    expanding across the twin ensemble, applies Per-Q Parity BN (normal BN on even, zero-mean
    second-moment BN on odd), and runs two half-width parity GEMMs with ``FrozenEmbed`` pruning
    during actor updates.
    """

    def __init__(
        self,
        num_ensemble: int,
        obs_perm: list[int],
        obs_sign: list[float],
        act_perm: list[int],
        act_sign: list[float],
        hidden_dim: int,
    ) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"PairedEquivSplitEmbedder requires even hidden_dim, got {hidden_dim}")
        self.obs_dim = len(obs_perm)
        self.action_dim = len(act_perm)
        self.hidden_dim = int(hidden_dim)

        self.register_buffer("obs_perm", torch.tensor(obs_perm, dtype=torch.long), persistent=False)
        self.register_buffer("obs_sign", torch.tensor(obs_sign, dtype=torch.float32), persistent=False)
        self.register_buffer("act_perm", torch.tensor(act_perm, dtype=torch.long), persistent=False)
        self.register_buffer("act_sign", torch.tensor(act_sign, dtype=torch.float32), persistent=False)

        s_se, s_so, s_pi, s_pj, s_ps = _involution_even_odd_indices(obs_perm, obs_sign)
        a_se, a_so, a_pi, a_pj, a_ps = _involution_even_odd_indices(act_perm, act_sign)
        self.s_even_dim = len(s_se) + len(s_pi)
        self.s_odd_dim = len(s_so) + len(s_pi)
        self.a_even_dim = len(a_se) + len(a_pi)
        self.a_odd_dim = len(a_so) + len(a_pi)
        assert self.s_even_dim + self.s_odd_dim == self.obs_dim
        assert self.a_even_dim + self.a_odd_dim == self.action_dim
        self.even_dim = self.s_even_dim + self.a_even_dim
        self.odd_dim = self.s_odd_dim + self.a_odd_dim

        self.register_buffer("_s_se", torch.tensor(s_se, dtype=torch.long), persistent=False)
        self.register_buffer("_s_so", torch.tensor(s_so, dtype=torch.long), persistent=False)
        self.register_buffer("_s_pi", torch.tensor(s_pi, dtype=torch.long), persistent=False)
        self.register_buffer("_s_pj", torch.tensor(s_pj, dtype=torch.long), persistent=False)
        self.register_buffer("_s_ps", torch.tensor(s_ps, dtype=torch.float32), persistent=False)

        self.register_buffer("_a_se", torch.tensor(a_se, dtype=torch.long), persistent=False)
        self.register_buffer("_a_so", torch.tensor(a_so, dtype=torch.long), persistent=False)
        self.register_buffer("_a_pi", torch.tensor(a_pi, dtype=torch.long), persistent=False)
        self.register_buffer("_a_pj", torch.tensor(a_pj, dtype=torch.long), persistent=False)
        self.register_buffer("_a_ps", torch.tensor(a_ps, dtype=torch.float32), persistent=False)

        self.even_norm = EnsembleUnitBatchNorm(num_ensemble, self.even_dim)
        self.odd_norm = EnsembleOddUnitBatchNorm(num_ensemble, self.odd_dim)
        # Keep `.norm` alias exposing reflection tables for diagnostics/tests.
        self.norm = self.even_norm
        # Weight shape (E, H//2, D_s + D_a) laid out as [s_even, a_even | s_odd, a_odd]
        self.w = EnsembleUnitLinear(num_ensemble, self.obs_dim + self.action_dim, hidden_dim // 2)

    def forward_split(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
    ) -> torch.Tensor:
        num_qs = int(self.w.weight.shape[0])
        wt = self.w.weight  # (E, H/2, even_dim + odd_dim)
        se_d, so_d = self.s_even_dim, self.s_odd_dim
        off_odd = self.even_dim

        # Single-pass 2D orthogonal Z2 projection BEFORE ensemble expansion (0.5x memory traffic).
        s_e2, s_o2 = _project_even_odd(
            observations, self._s_se, self._s_so, self._s_pi, self._s_pj, self._s_ps
        )
        a_e2, a_o2 = _project_even_odd(
            actions, self._a_se, self._a_so, self._a_pi, self._a_pj, self._a_ps
        )

        if training:
            x_e = torch.cat((s_e2, a_e2), dim=-1).unsqueeze(0).expand(num_qs, -1, -1)
            x_o = torch.cat((s_o2, a_o2), dim=-1).unsqueeze(0).expand(num_qs, -1, -1)
            x_e = self.even_norm(x_e, training=True)
            x_o = self.odd_norm(x_o, training=True)
            y_e = torch.bmm(x_e, wt[:, :, :off_odd].transpose(1, 2))
            y_o = torch.bmm(x_o, wt[:, :, off_odd:].transpose(1, 2))
        else:
            bn_e = self.even_norm
            s_e = s_e2.detach().unsqueeze(0).expand(num_qs, -1, -1)
            a_e = a_e2.unsqueeze(0).expand(num_qs, -1, -1)
            s_e_norm = (
                (s_e - bn_e.running_mean[:, :se_d].unsqueeze(1))
                * torch.rsqrt(bn_e.running_var[:, :se_d].unsqueeze(1) + bn_e.eps)
                * bn_e.weight[:, :se_d].unsqueeze(1)
                + bn_e.bias[:, :se_d].unsqueeze(1)
            )
            a_e_norm = (
                (a_e - bn_e.running_mean[:, se_d:].unsqueeze(1))
                * torch.rsqrt(bn_e.running_var[:, se_d:].unsqueeze(1) + bn_e.eps)
                * bn_e.weight[:, se_d:].unsqueeze(1)
                + bn_e.bias[:, se_d:].unsqueeze(1)
            )
            s_o = s_o2.detach().unsqueeze(0).expand(num_qs, -1, -1)
            a_o = a_o2.unsqueeze(0).expand(num_qs, -1, -1)
            s_o_norm = self.odd_norm.forward_slice_eval(s_o, 0, so_d)
            a_o_norm = self.odd_norm.forward_slice_eval(a_o, so_d, self.odd_dim)

            w_e = wt[:, :, :off_odd]
            w_o = wt[:, :, off_odd:]
            if actions.requires_grad and not wt.requires_grad:
                mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else wt.dtype
                y_e = FrozenEmbed.apply(
                    s_e_norm.detach().to(mm_dtype), a_e_norm.to(mm_dtype), w_e.detach().to(mm_dtype)
                )
                y_o = FrozenEmbed.apply(
                    s_o_norm.detach().to(mm_dtype), a_o_norm.to(mm_dtype), w_o.detach().to(mm_dtype)
                )
            else:
                y_e = torch.bmm(torch.cat((s_e_norm, a_e_norm), dim=-1), w_e.transpose(1, 2))
                y_o = torch.bmm(torch.cat((s_o_norm, a_o_norm), dim=-1), w_o.transpose(1, 2))
        return torch.cat((y_e + y_o, y_e - y_o), dim=-1)


class EnsemblePairedBlockLinear(EnsembleUnitLinear):
    """Hadamard block-circulant ``[[A, B], [B, A]]`` ensemble linear layer (0.5x FLOPs & params)."""

    def __init__(self, num_ensemble: int, input_dim: int, output_dim: int) -> None:
        if input_dim % 2 != 0 or output_dim % 2 != 0:
            raise ValueError(
                f"EnsemblePairedBlockLinear requires even dims, got ({input_dim}, {output_dim})"
            )
        super().__init__(num_ensemble, input_dim, output_dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact Hadamard identity in a single batched 2*E bmm:
        #   [[A, B], [B, A]] [u; v] = 0.5 * [(A+B)(u+v) + (A-B)(u-v); (A+B)(u+v) - (A-B)(u-v)]
        e_dim, _, in_dim = x.shape
        h_in = in_dim // 2
        w = self.weight  # (E, out/2, in)
        a_w, b_w = w[:, :, :h_in], w[:, :, h_in:]
        u, v = x[:, :, :h_in], x[:, :, h_in:]
        w_sd = torch.cat((a_w + b_w, a_w - b_w), dim=0)
        x_sd = torch.cat((u + v, u - v), dim=0)
        y_sd = torch.bmm(x_sd, w_sd.transpose(1, 2))
        y_sum, y_diff = y_sd[:e_dim], y_sd[e_dim:]
        return torch.cat((0.5 * (y_sum + y_diff), 0.5 * (y_sum - y_diff)), dim=-1)


class EnsemblePairedBatchNorm(EnsembleUnitBatchNorm):
    """Zero-copy 4D pooled shared-half BatchNorm over ``[u, v]``: exact ``swap_halves`` equivariance."""

    def __init__(
        self, num_ensemble: int, width: int, momentum: float = 0.01, eps: float = 1e-5
    ) -> None:
        if width % 2 != 0:
            raise ValueError(f"EnsemblePairedBatchNorm requires even width, got {width}")
        super().__init__(num_ensemble, width // 2, momentum=momentum, eps=eps)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        e_dim, b_dim, width = x.shape
        half = width // 2
        # Zero-copy 4D view (E, B, 2, H/2) pools both halves [u, v] without copying 2B buffers!
        x4 = x.reshape(e_dim, b_dim, 2, half)
        if training:
            mean = x4.mean(dim=(1, 2), keepdim=True)
            var = x4.var(dim=(1, 2), correction=0, keepdim=True)
            with torch.no_grad():
                n2 = max(2 * b_dim, 2)
                corr = n2 / max(n2 - 1, 1)
                self.running_mean.lerp_(mean.reshape(e_dim, half).float(), self.momentum)
                self.running_var.lerp_((var.reshape(e_dim, half) * corr).float(), self.momentum)
            normed = (x4 - mean) * torch.rsqrt(var + self.eps)
        else:
            rm = self.running_mean.view(e_dim, 1, 1, half)
            rv = self.running_var.view(e_dim, 1, 1, half)
            normed = (x4 - rm) * torch.rsqrt(rv + self.eps)
        out = normed * self.weight.view(e_dim, 1, 1, half) + self.bias.view(e_dim, 1, 1, half)
        return out.reshape(e_dim, b_dim, width)


class EnsemblePairedBlock(nn.Module):
    """Z2-equivariant residual critic block using Hadamard paired linear & shared-half BN."""

    def __init__(self, num_ensemble: int, hidden_dim: int, expansion: int = 2) -> None:
        super().__init__()
        inner = hidden_dim * expansion
        self.w1 = EnsemblePairedBlockLinear(num_ensemble, hidden_dim, inner)
        self.norm1 = EnsemblePairedBatchNorm(num_ensemble, inner)
        self.w2 = EnsemblePairedBlockLinear(num_ensemble, inner, hidden_dim)
        self.norm2 = EnsemblePairedBatchNorm(num_ensemble, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        x = F.relu(self.norm1(self.w1(x), training=training))
        x = F.relu(self.norm2(self.w2(x), training=training))
        return x + residual


class EnsemblePairedEvenRMSNorm(EnsembleUnitRMSNorm):
    """Shared-half RMSNorm followed by orthonormal Z2-invariant even readout ``(u + v) / sqrt(2)``."""

    def __init__(self, num_ensemble: int, width: int, eps: float = 1e-6) -> None:
        if width % 2 != 0:
            raise ValueError(f"EnsemblePairedEvenRMSNorm requires even width, got {width}")
        super().__init__(num_ensemble, width // 2, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x_norm = x / rms
        u, v = x_norm.chunk(2, dim=-1)
        return ((u + v) * math.sqrt(0.5)) * self.weight.unsqueeze(1)


class PairedEquivDoubleCritic(nn.Module):
    """Exact Z2-invariant distributional double critic (``Q(Ms, Ma) == Q(s, a)``)."""

    def __init__(
        self,
        *,
        num_blocks: int,
        obs_perm: list[int],
        obs_sign: list[float],
        act_perm: list[int],
        act_sign: list[float],
        hidden_dim: int,
        expansion: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"PairedEquivDoubleCritic requires even hidden_dim, got {hidden_dim}")
        self.embedder = PairedEquivSplitEmbedder(
            num_qs, obs_perm, obs_sign, act_perm, act_sign, hidden_dim
        )
        self.encoder = nn.ModuleList(
            [EnsemblePairedBlock(num_qs, hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.post_norm = EnsemblePairedEvenRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=hidden_dim // 2,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
        )
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        for mod in self.modules():
            if mod is not self and callable(getattr(mod, "normalize_parameters", None)):
                if len(list(mod.children())) == 0:
                    mod.normalize_parameters()  # type: ignore[operator]

    def trunk_forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
    ) -> torch.Tensor:
        x = self.embedder.forward_split(observations, actions, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return x

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.trunk_forward(observations, actions, training=training)
        x = self.post_norm(x)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(x))


def _rebuild_critic_optimizer(learner: Any) -> None:
    old = learner.critic_optimizer
    if old.state:
        raise ValueError("Critic architecture options must be installed before the first critic update")
    learner.critic_optimizer = type(old)(learner.critic.parameters(), **old.defaults)
    learner.critic_scheduler = optim.lr_scheduler.LambdaLR(
        learner.critic_optimizer, learner.critic_scheduler.lr_lambdas[0]
    )


class SplitFirstLayerDoubleCritic(nn.Module):
    """``FlashSACDoubleCritic`` drop-in using ``SplitStateActionEmbedder`` (deepcopy safe)."""

    def __init__(
        self,
        *,
        embedder: SplitStateActionEmbedder,
        encoder: nn.ModuleList,
        post_norm: nn.Module,
        predictor: nn.Module,
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.encoder = encoder
        self.post_norm = post_norm
        self.predictor = predictor

    def normalize_parameters(self) -> None:
        for mod in self.modules():
            if mod is not self and callable(getattr(mod, "normalize_parameters", None)):
                if len(list(mod.children())) == 0:
                    mod.normalize_parameters()  # type: ignore[operator]

    def trunk_forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
    ) -> torch.Tensor:
        x = self.embedder.forward_split(observations, actions, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return x

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.trunk_forward(observations, actions, training=training)
        x = self.post_norm(x)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(x))


def apply_critic_split_first_layer(learner: Any) -> None:
    """Install ``SplitStateActionEmbedder`` on a standard ``FlashSACDoubleCritic``."""
    old = learner.critic
    if isinstance(old, (PairedEquivDoubleCritic, SplitFirstLayerDoubleCritic)):
        return
    num_qs, hidden_dim, total_in = (int(x) for x in old.embedder.w.weight.shape)
    obs_dim = int(learner.critic_obs_dim)
    action_dim = int(learner.action_dim)
    if obs_dim + action_dim != total_in:
        raise ValueError(
            f"critic embedder input dim {total_in} != critic_obs_dim ({obs_dim}) + action_dim ({action_dim})"
        )
    new_emb = SplitStateActionEmbedder(num_qs, obs_dim, action_dim, hidden_dim).to(learner.device)
    with torch.no_grad():
        new_emb.norm.load_state_dict(old.embedder.norm.state_dict())
        new_emb.w.load_state_dict(old.embedder.w.state_dict())
    critic = SplitFirstLayerDoubleCritic(
        embedder=new_emb,
        encoder=old.encoder,
        post_norm=old.post_norm,
        predictor=old.predictor,
    ).to(learner.device)
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)
    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()
    _rebuild_critic_optimizer(learner)
    learner.critic_split_first_layer = True


def resolve_critic_reflection_tables(
    algo_cfg: dict[str, Any] | Any,
    *,
    critic_obs_dim: int,
    action_dim: int,
    spec: Any = None,
) -> tuple[list[int], list[float], list[int], list[float]]:
    """Derive exact critic & action Z2 mirror tables from ``replay_batch_transform``."""
    from .mirror import ReplayMirrorTransform

    ap = algo_cfg.get("algo_params", {}) if hasattr(algo_cfg, "get") else {}
    rbt = ap.get("replay_batch_transform") if hasattr(ap, "get") else None
    if rbt is None or not hasattr(rbt, "get") or not rbt.get("kwargs"):
        raise ValueError(
            "critic_equivariant_mode='paired_1x' requires algo_params.replay_batch_transform.kwargs "
            "to derive exact critic & action reflection permutations"
        )
    kw = dict(rbt["kwargs"])
    kw["fused_cuda"] = False
    if spec is not None:
        kw["spec"] = spec
    tx = ReplayMirrorTransform(**kw)
    if tx.has_asymmetric_joint_bounds:
        raise ValueError(
            "critic_equivariant_mode='paired_1x' requires symmetric left-right joint bounds"
        )
    c_perm, c_sign = tx._maps["critic"]
    a_perm, a_sign = tx._maps["action"]
    if len(c_perm) != int(critic_obs_dim) or len(a_perm) != int(action_dim):
        raise ValueError(
            f"Critic mirror table dim ({len(c_perm)}, {len(a_perm)}) != "
            f"expected ({critic_obs_dim}, {action_dim})"
        )
    return list(c_perm), [float(v) for v in c_sign], list(a_perm), [float(v) for v in a_sign]


def apply_equivariant_critic(
    learner: Any,
    *,
    mode: str,
    expansion: int,
    obs_perm: list[int],
    obs_sign: list[float],
    act_perm: list[int],
    act_sign: list[float],
) -> None:
    """Replace ``learner.critic`` and ``target_critic`` with ``PairedEquivDoubleCritic``."""
    if mode == "none":
        return
    if mode != "paired_1x":
        raise ValueError(f"Unsupported critic_equivariant_mode={mode!r}; expected 'none' or 'paired_1x'")
    old = learner.critic
    num_qs, num_bins, hidden_dim = (int(x) for x in old.predictor.logit_w.weight.shape)
    support = old.predictor.support
    critic = PairedEquivDoubleCritic(
        num_blocks=len(old.encoder),
        obs_perm=obs_perm,
        obs_sign=obs_sign,
        act_perm=act_perm,
        act_sign=act_sign,
        hidden_dim=hidden_dim,
        expansion=int(expansion),
        num_bins=num_bins,
        min_v=float(support[0]),
        max_v=float(support[-1]),
        num_qs=num_qs,
        device="cpu",
    )
    critic.to(learner.device)
    critic.normalize_parameters()
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)
    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()
    _rebuild_critic_optimizer(learner)
    learner.critic_equivariant_mode = mode
    learner.critic_split_first_layer = True
    learner.critic_expansion = int(expansion)


__all__ = [
    "EnsembleOddUnitBatchNorm",
    "EnsemblePairedBatchNorm",
    "EnsemblePairedBlock",
    "EnsemblePairedBlockLinear",
    "EnsemblePairedEvenRMSNorm",
    "FrozenEmbed",
    "PairedEquivDoubleCritic",
    "PairedEquivSplitEmbedder",
    "SplitStateActionEmbedder",
    "apply_critic_split_first_layer",
    "apply_equivariant_critic",
    "resolve_critic_reflection_tables",
]
