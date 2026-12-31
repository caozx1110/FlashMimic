"""Opt-in Muon optimizer (BF16 Newton-Schulz orthogonalization) paired with AdamW.

Strictly default-off. Applies 5-step Newton-Schulz orthogonalization with Keller Jordan
coefficients ``(3.4445, -4.7750, 2.0315)``, Nesterov momentum ``0.95``, and
``max(1.0, out / in) ** 0.5`` aspect-ratio scaling to hidden 2D (and batched 3D ensemble)
linear weights of Actor and/or Critic, while keeping fused AdamW for output heads,
embeddings, norms, residual alphas, biases, and ``log_temp``.

Designed for zero host-sync and full compatibility with ``torch.compile`` and whole-cycle
CUDA Graphs (``use_learner_cuda_graph: true``), including device-side ``found_inf`` finite
gating and dynamic tensor LR staging.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn, optim

MUON_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

_ALLOWED_MUON_KEYS = frozenset(
    {
        "enabled",
        "lr",
        "critic_lr",
        "momentum",
        "nesterov",
        "ns_steps",
        "weight_decay",
        "apply_to",
        "include_in_proj",
        "compile_ns",
    }
)


@dataclass(frozen=True)
class MuonConfig:
    """Validated opt-in configuration for Muon hidden-layer optimization."""

    enabled: bool = False
    lr: float = 0.02
    critic_lr: float | None = None
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    weight_decay: float = 0.0
    apply_to: str = "both"  # "both" | "actor" | "critic"
    include_in_proj: bool = False
    compile_ns: bool = True

    @property
    def effective_critic_lr(self) -> float:
        return float(self.lr if self.critic_lr is None else self.critic_lr)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "lr": float(self.lr),
            "critic_lr": self.critic_lr,
            "momentum": float(self.momentum),
            "nesterov": bool(self.nesterov),
            "ns_steps": int(self.ns_steps),
            "weight_decay": float(self.weight_decay),
            "apply_to": str(self.apply_to),
            "include_in_proj": bool(self.include_in_proj),
            "compile_ns": bool(self.compile_ns),
        }


def parse_muon_config(raw: Any) -> MuonConfig | None:
    """Parse ``algo.algo_params.muon``; returns ``None`` when absent or disabled."""
    if raw is None:
        return None
    if isinstance(raw, MuonConfig):
        return raw if raw.enabled else None
    if isinstance(raw, bool):
        return MuonConfig(enabled=True) if raw else None
    if not isinstance(raw, Mapping):
        raise ValueError(f"algo_params.muon must be a bool or mapping, got {type(raw).__name__}")
    unknown = set(raw.keys()) - _ALLOWED_MUON_KEYS
    if unknown:
        raise ValueError(f"Unknown algo_params.muon keys: {sorted(unknown)}")
    enabled = bool(raw.get("enabled", True))
    if not enabled:
        return None

    def _pos_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"muon.{name} must be a finite number, got {val!r}")
        fv = float(val)
        if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
            raise ValueError(f"muon.{name} out of range: {val!r}")
        return fv

    lr = _pos_float(raw.get("lr", 0.02), "lr")
    raw_clr = raw.get("critic_lr", None)
    critic_lr = None if raw_clr is None else _pos_float(raw_clr, "critic_lr")
    momentum = _pos_float(raw.get("momentum", 0.95), "momentum", allow_zero=True)
    if momentum >= 1.0:
        raise ValueError(f"muon.momentum must be in [0, 1), got {momentum!r}")
    nesterov = raw.get("nesterov", True)
    if not isinstance(nesterov, bool):
        raise ValueError(f"muon.nesterov must be bool, got {nesterov!r}")
    ns_steps = raw.get("ns_steps", 5)
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1 or ns_steps > 15:
        raise ValueError(f"muon.ns_steps must be int in [1, 15], got {ns_steps!r}")
    weight_decay = _pos_float(raw.get("weight_decay", 0.0), "weight_decay", allow_zero=True)
    apply_to = str(raw.get("apply_to", "both")).strip().lower()
    if apply_to not in ("both", "actor", "critic"):
        raise ValueError(f"muon.apply_to must be 'both', 'actor', or 'critic', got {apply_to!r}")
    include_in_proj = raw.get("include_in_proj", False)
    if not isinstance(include_in_proj, bool):
        raise ValueError(f"muon.include_in_proj must be bool, got {include_in_proj!r}")
    compile_ns = raw.get("compile_ns", True)
    if not isinstance(compile_ns, bool):
        raise ValueError(f"muon.compile_ns must be bool, got {compile_ns!r}")

    return MuonConfig(
        enabled=True,
        lr=lr,
        critic_lr=critic_lr,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        weight_decay=weight_decay,
        apply_to=apply_to,
        include_in_proj=include_in_proj,
        compile_ns=compile_ns,
    )


def newton_schulz_orthogonalize(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in BF16 with FP32 norm/output.

    Supports both 2D matrices ``(out, in)`` and batched 3D ensemble weights ``(E, out, in)``.
    Uses Keller Jordan coefficients ``(3.4445, -4.7750, 2.0315)`` and returns an FP32
    update direction whose singular values cluster tightly around ``1.0`` (without
    applying the ``max(1.0, out / in) ** 0.5`` factor, which is applied by the optimizer).
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Muon Newton-Schulz requires 2D or 3D tensor, got shape {tuple(grad.shape)}")
    a, b, c = MUON_NS_COEFFS
    g_f32 = grad.float()
    transposed = g_f32.shape[-2] > g_f32.shape[-1]
    if transposed:
        g_f32 = g_f32.transpose(-2, -1)
    # Frobenius normalization in FP32 ensures spectral norm <= 1 before BF16 iteration.
    norm = torch.linalg.vector_norm(g_f32, ord=2, dim=(-2, -1), keepdim=True).clamp_min(eps)
    x = (g_f32 / norm).to(torch.bfloat16)
    if x.ndim == 2:
        for _ in range(steps):
            a_mat = x @ x.transpose(-2, -1)
            b_mat = b * a_mat + c * (a_mat @ a_mat)
            x = a * x + b_mat @ x
    else:
        for _ in range(steps):
            a_mat = torch.bmm(x, x.transpose(-2, -1))
            b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
            x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(-2, -1)
    return x.float()


def partition_muon_parameters(
    module: nn.Module,
    *,
    role: str,
    include_in_proj: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str]]:
    """Split ``module`` parameters into ``(muon_params, adam_params, muon_names)``.

    Hidden linear weight matrices inside ``encoder`` (``nn.Linear`` / ``UnitLinear`` for
    Actor; ``EnsembleUnitLinear`` / ``EnsembleBlockLinear`` / ``EnsemblePairedBlockLinear``
    for Critic) go to Muon. Output heads (``predictor.*``), input embeddings (``embedder.*``,
    ``in_proj.*`` unless ``include_in_proj=True``), BatchNorm/RMSNorm scales, biases, and
    residual alphas stay strictly on AdamW.
    """
    from unilab.rl.algos.flash_sac.layers import EnsembleUnitLinear, UnitLinear

    if role not in ("actor", "critic"):
        raise ValueError(f"Unsupported Muon role {role!r}; expected 'actor' or 'critic'")

    muon_ids: set[int] = set()
    muon_params: list[nn.Parameter] = []
    muon_names: list[str] = []

    for mod_name, mod in module.named_modules():
        in_scope = mod_name.startswith("encoder.") or (
            include_in_proj
            and (
                (role == "actor" and mod_name.startswith("in_proj"))
                or (role == "critic" and mod_name.startswith("embedder.w"))
            )
        )
        if not in_scope:
            continue
        if isinstance(mod, UnitLinear):
            p = mod.w.weight
            if p.requires_grad and p.ndim == 2 and id(p) not in muon_ids:
                muon_ids.add(id(p))
                muon_params.append(p)
                muon_names.append(f"{mod_name}.w.weight")
        elif isinstance(mod, EnsembleUnitLinear):
            p = mod.weight
            if p.requires_grad and p.ndim == 3 and id(p) not in muon_ids:
                muon_ids.add(id(p))
                muon_params.append(p)
                muon_names.append(f"{mod_name}.weight")
        elif isinstance(mod, nn.Linear) and not mod_name.endswith(".w"):
            p = mod.weight
            if p.requires_grad and p.ndim == 2 and id(p) not in muon_ids:
                muon_ids.add(id(p))
                muon_params.append(p)
                muon_names.append(f"{mod_name}.weight")

    adam_params = [p for p in module.parameters() if p.requires_grad and id(p) not in muon_ids]
    return muon_params, adam_params, muon_names


class HybridMuonAdamW(optim.Optimizer):
    """CUDA-Graph-safe hybrid optimizer running Muon on hidden matrices & fused AdamW on the rest.

    Exposes standard ``torch.optim.Optimizer`` param groups (group 0 = Muon, group 1 = AdamW)
    so ``LambdaLR``, ``state_dict``/``load_state_dict``, gradient zeroing, and finite checks
    work identically to ``torch.optim.Adam``/``AdamW``.

    Inside whole-cycle CUDA Graph capture, ``stage_lr_tensor(base_lr_tensor)`` binds a single
    0-D CUDA tensor from the learner's schedule and applies ``lr_ratio = muon_lr / adam_lr``
    purely on-device, while honoring ``self.found_inf`` with zero host synchronization.
    """

    def __init__(
        self,
        *,
        muon_params: Iterable[nn.Parameter],
        adam_params: Iterable[nn.Parameter],
        muon_lr: float,
        adam_lr: float,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        adam_weight_decay: float = 0.0,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_weight_decay: float = 0.0,
        fused_adam: bool = False,
        capturable: bool = False,
        compile_ns: bool = False,
    ) -> None:
        m_list = list(muon_params)
        a_list = list(adam_params)
        if not m_list:
            raise ValueError("HybridMuonAdamW requires at least one Muon hidden matrix parameter")
        if adam_lr <= 0.0 or muon_lr <= 0.0:
            raise ValueError(f"HybridMuonAdamW requires positive LRs, got muon={muon_lr}, adam={adam_lr}")

        self._muon_lr_ratio = float(muon_lr) / float(adam_lr)
        self._muon_ns_steps = int(muon_ns_steps)
        self._muon_nesterov = bool(muon_nesterov)
        self._fused_adam = bool(fused_adam)
        self._capturable = bool(capturable)
        self._staged_base_lr: torch.Tensor | None = None
        self.grad_scale: torch.Tensor | None = None
        self.found_inf: torch.Tensor | None = None

        param_groups: list[dict[str, Any]] = [
            {
                "params": m_list,
                "lr": float(muon_lr),
                "momentum": float(muon_momentum),
                "weight_decay": float(muon_weight_decay),
                "is_muon": True,
                "lr_ratio": self._muon_lr_ratio,
            },
        ]
        if a_list:
            param_groups.append(
                {
                    "params": a_list,
                    "lr": float(adam_lr),
                    "betas": tuple(float(b) for b in betas),
                    "eps": float(eps),
                    "weight_decay": float(adam_weight_decay),
                    "decoupled_weight_decay": bool(adam_weight_decay > 0.0),
                    "is_muon": False,
                    "lr_ratio": 1.0,
                }
            )
        defaults = dict(
            lr=float(adam_lr),
            betas=tuple(float(b) for b in betas),
            eps=float(eps),
            weight_decay=float(adam_weight_decay),
        )
        super().__init__(param_groups, defaults)

        # Internal fused/capturable AdamW operating directly on the non-Muon parameters.
        self._adam: optim.Adam | None = None
        if a_list:
            adam_kw: dict[str, Any] = {
                "lr": float(adam_lr),
                "betas": tuple(float(b) for b in betas),
                "eps": float(eps),
                "weight_decay": float(adam_weight_decay),
                "decoupled_weight_decay": bool(adam_weight_decay > 0.0),
            }
            if fused_adam:
                adam_kw["fused"] = True
            if capturable:
                adam_kw["capturable"] = True
            self._adam = optim.Adam(a_list, **adam_kw)

        # Optional torch.compile for Newton-Schulz orthogonalization on CUDA (no inner cudagraphs).
        # Fail fast if compiler setup fails so silent eager fallback cannot mask regressions.
        self._ns_fn = newton_schulz_orthogonalize
        self._ns_compiled = False
        if compile_ns and m_list[0].is_cuda:
            self._ns_fn = torch.compile(
                newton_schulz_orthogonalize,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            self._ns_compiled = True

    @property
    def ns_compiled(self) -> bool:
        return bool(self._ns_compiled)

    def stage_lr_tensor(self, base_lr_tensor: torch.Tensor) -> None:
        """Bind a persistent 0-D device LR tensor (Adam scale) for CUDA Graph replay."""
        self._staged_base_lr = base_lr_tensor
        if self._adam is not None:
            self._adam.param_groups[0]["lr"] = base_lr_tensor

    def clear_staged_lr(self) -> None:
        self._staged_base_lr = None
        if self._adam is not None and len(self.param_groups) > 1:
            self._adam.param_groups[0]["lr"] = self.param_groups[1]["lr"]

    def _sync_adam_hyperparams(self) -> None:
        if self._adam is None or len(self.param_groups) < 2:
            return
        src = self.param_groups[1]
        dst = self._adam.param_groups[0]
        if self._staged_base_lr is not None:
            dst["lr"] = self._staged_base_lr
        else:
            dst["lr"] = src["lr"]
        dst["betas"] = src["betas"]
        dst["eps"] = src["eps"]
        dst["weight_decay"] = src["weight_decay"]
        dst["decoupled_weight_decay"] = src.get("decoupled_weight_decay", False)
        if self._fused_adam:
            if self.found_inf is not None:
                setattr(self._adam, "found_inf", self.found_inf)
            if self.grad_scale is not None:
                setattr(self._adam, "grad_scale", self.grad_scale)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        found_inf = getattr(self, "found_inf", None)
        ok_mask: torch.Tensor | None = None
        ok_float: torch.Tensor | None = None
        if isinstance(found_inf, torch.Tensor):
            if not self._fused_adam and not found_inf.is_cuda:
                # Eager CPU fallback: non-fused PyTorch Adam rejects found_inf attribute.
                if float(found_inf.item()) > 0.0:
                    return loss
            else:
                ok_mask = found_inf == 0
                ok_float = ok_mask.to(torch.float32)

        # 1. Muon hidden 2D/3D matrix group
        m_group = self.param_groups[0]
        beta = float(m_group["momentum"])
        wd = float(m_group["weight_decay"])
        ratio = float(m_group["lr_ratio"])
        if self._staged_base_lr is not None:
            lr_eff: torch.Tensor | float = self._staged_base_lr * ratio
        else:
            raw_lr = m_group["lr"]
            lr_eff = raw_lr * ratio if isinstance(raw_lr, torch.Tensor) else float(raw_lr)

        if ok_float is not None:
            lr_gated: torch.Tensor | float = (
                lr_eff * ok_float if isinstance(lr_eff, torch.Tensor) else ok_float * lr_eff
            )
        else:
            lr_gated = lr_eff

        # Group same-shape matrices to run Newton-Schulz in one batched bmm call per shape
        # (e.g., all 6 Actor [512, 1024] hidden weights -> single [6, 512, 1024] 5-step NS!).
        shape_buckets: dict[tuple[int, ...], list[tuple[nn.Parameter, torch.Tensor]]] = {}
        for p in m_group["params"]:
            if p.grad is None:
                continue
            g = p.grad.float()
            if ok_mask is not None:
                # Sanitize invalid gradients before momentum & NS (0 * NaN is NaN).
                g = torch.where(ok_mask, g, torch.zeros_like(g))
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            buf = state["momentum_buffer"]
            if ok_mask is not None:
                new_buf = buf * beta + g
                buf.copy_(torch.where(ok_mask, new_buf, buf))
                u = g + beta * new_buf if self._muon_nesterov else new_buf
            else:
                buf.mul_(beta).add_(g)
                u = g.add(buf, alpha=beta) if self._muon_nesterov else buf
            shape_buckets.setdefault(tuple(p.shape), []).append((p, u))

        for shp, items in shape_buckets.items():
            if len(items) == 1:
                orth_list = [self._ns_fn(items[0][1], steps=self._muon_ns_steps)]
            elif len(shp) == 2:
                u_batch = torch.stack([u for _, u in items], dim=0)  # (K, out, in)
                o_batch = self._ns_fn(u_batch, steps=self._muon_ns_steps)
                orth_list = list(o_batch.unbind(0))
            else:
                # 3D ensemble weights (E, out, in): concatenate along batch dim -> (K*E, out, in)
                e_dim = shp[0]
                u_batch = torch.cat([u for _, u in items], dim=0)
                o_batch = self._ns_fn(u_batch, steps=self._muon_ns_steps)
                orth_list = list(o_batch.split(e_dim, dim=0))

            out_dim, in_dim = int(shp[-2]), int(shp[-1])
            aspect_scale = math.sqrt(max(1.0, float(out_dim) / float(in_dim)))

            for (p, _), orth in zip(items, orth_list, strict=True):
                if ok_mask is not None:
                    lr_t = (
                        lr_eff.to(p.dtype)
                        if isinstance(lr_eff, torch.Tensor)
                        else torch.tensor(float(lr_eff), device=p.device, dtype=p.dtype)
                    )
                    base_p = p * (1.0 - lr_t * wd) if wd > 0.0 else p
                    new_p = base_p - orth.to(p.dtype) * (lr_t * aspect_scale)
                    p.copy_(torch.where(ok_mask, new_p, p))
                elif isinstance(lr_gated, torch.Tensor):
                    step_scale = lr_gated.to(p.dtype) * aspect_scale
                    if wd > 0.0:
                        p.mul_(1.0 - lr_gated.to(p.dtype) * wd)
                    p.addcmul_(orth.to(p.dtype), -step_scale)
                else:
                    if wd > 0.0:
                        p.mul_(1.0 - lr_gated * wd)
                    p.add_(orth.to(p.dtype), alpha=-(lr_gated * aspect_scale))

        # 2. AdamW non-hidden group (output heads, embeddings, norms, alphas, biases)
        if self._adam is not None:
            self._sync_adam_hyperparams()
            self._adam.step()
            # Keep mirror state references in self.state for UniLab's state checks/zeroing.
            for p, st in self._adam.state.items():
                self.state[p] = st

        return loss

    def state_dict(self) -> dict[str, Any]:
        # Snapshot own Muon state and internal Adam state cleanly.
        muon_state: dict[int, dict[str, Any]] = {}
        for idx, p in enumerate(self.param_groups[0]["params"]):
            if p in self.state:
                muon_state[idx] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in self.state[p].items()
                }
        return {
            "muon_state": muon_state,
            "adam_state": self._adam.state_dict() if self._adam is not None else None,
            "param_groups": [
                {k: v for k, v in g.items() if k != "params"} for g in self.param_groups
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for group, saved_g in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for k, v in saved_g.items():
                if k != "params":
                    group[k] = v
        # Rebuild outer state strictly from the snapshot so stale momentum cannot survive
        # an empty or partial restore.
        self.state.clear()
        saved_muon = state_dict.get("muon_state") or {}
        for idx, p in enumerate(self.param_groups[0]["params"]):
            if idx in saved_muon:
                st = saved_muon[idx]
                self.state[p] = {
                    k: (v.to(device=p.device, dtype=v.dtype).clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in st.items()
                }
        if self._adam is not None:
            if state_dict.get("adam_state") is not None:
                self._adam.load_state_dict(state_dict["adam_state"])
                for p, st in self._adam.state.items():
                    self.state[p] = st
            else:
                self._adam.state.clear()


def apply_muon_optimizer(learner: Any, spec: Any) -> MuonConfig | None:
    """Install opt-in ``HybridMuonAdamW`` on Actor and/or Critic before first update."""
    cfg = parse_muon_config(spec)
    if cfg is None:
        return None
    if learner.actor_optimizer.state or learner.critic_optimizer.state:
        raise ValueError("apply_muon_optimizer must be called before the first optimizer step")

    is_cuda = torch.device(learner.device).type == "cuda"
    use_fused = is_cuda
    use_capturable = is_cuda

    def _install_one(role: str, module: nn.Module, old_opt: optim.Optimizer, old_sched: Any, muon_lr: float):
        muon_p, adam_p, muon_names = partition_muon_parameters(
            module, role=role, include_in_proj=cfg.include_in_proj
        )
        old_g = old_opt.param_groups[0]
        adam_lr = float(old_g.get("initial_lr", old_g["lr"]))
        betas = tuple(float(b) for b in old_g.get("betas", (0.9, 0.99)))
        eps = float(old_g.get("eps", 1e-8))
        adam_wd = float(old_g.get("weight_decay", 0.0))
        new_opt = HybridMuonAdamW(
            muon_params=muon_p,
            adam_params=adam_p,
            muon_lr=muon_lr,
            adam_lr=adam_lr,
            betas=betas,
            eps=eps,
            adam_weight_decay=adam_wd,
            muon_momentum=cfg.momentum,
            muon_nesterov=cfg.nesterov,
            muon_ns_steps=cfg.ns_steps,
            muon_weight_decay=cfg.weight_decay,
            fused_adam=use_fused,
            capturable=use_capturable,
            compile_ns=cfg.compile_ns and is_cuda,
        )
        lr_fn = old_sched.lr_lambdas[0]
        new_sched = optim.lr_scheduler.LambdaLR(new_opt, lr_fn)
        return new_opt, new_sched, muon_names

    installed: dict[str, list[str]] = {}
    if cfg.apply_to in ("both", "actor"):
        learner.actor_optimizer, learner.actor_scheduler, m_names = _install_one(
            "actor", learner.actor, learner.actor_optimizer, learner.actor_scheduler, cfg.lr
        )
        installed["actor"] = m_names
    if cfg.apply_to in ("both", "critic"):
        learner.critic_optimizer, learner.critic_scheduler, m_names = _install_one(
            "critic",
            learner.critic,
            learner.critic_optimizer,
            learner.critic_scheduler,
            cfg.effective_critic_lr,
        )
        installed["critic"] = m_names

    learner.muon_config = cfg
    learner._muon_param_names = installed
    return cfg


__all__ = [
    "HybridMuonAdamW",
    "MUON_NS_COEFFS",
    "MuonConfig",
    "apply_muon_optimizer",
    "newton_schulz_orthogonalize",
    "partition_muon_parameters",
    "parse_muon_config",
]
