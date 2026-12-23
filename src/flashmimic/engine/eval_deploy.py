"""Evaluation on fixed clip IDs without auto-reset, exploration or observation noise."""

import numpy as np
import torch


@torch.no_grad()
def replay(env, policy, steps):
    graph = env.capture()
    fk = env.pos[:, env.ids.long()].clone()
    initial = env.obs.clone()
    failed = torch.zeros(env.n, 2, dtype=torch.bool, device=env.device)
    finished = torch.zeros_like(failed[:, 0])
    evidence = []
    for _ in range(steps):
        env.units.copy_(policy(env.obs).masked_fill(finished[:, None], 0.0))
        graph.replay()
        evidence.append(env.flags.clone())
        failed |= env.flags[:, :2].bool() & ~finished[:, None]
        finished |= (env.flags[:, 0] | env.flags[:, 2]).bool()
    env.check()
    if not finished.all().item():
        raise RuntimeError("incomplete")
    return dict(
        fk=fk.cpu().numpy(),
        obs=initial.cpu().numpy(),
        flags=torch.stack(evidence).byte().cpu().numpy(),
        failed_native=failed.any(1).cpu().numpy(),
    )


def gate(oracle, candidate):
    a, b = oracle["failed_native"], candidate["failed_native"]
    if a.shape != (862,) or b.shape != a.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError("heldout cohort")
    fk = np.linalg.norm(candidate["fk"] - oracle["fk"], axis=-1)
    if fk.shape != (862, 14) or not np.isfinite(fk).all():
        raise ValueError("14 bodies")
    count, baseline = int((~b).sum()), int((~a).sum())
    gap = abs(count - baseline) / baseline
    return dict(
        strict=count,
        baseline=baseline,
        relative_gap=gap,
        fk_max_m=float(fk.max()),
        passed=bool(gap <= 0.015 and fk.max() <= 1.0e-6),
    )


def export_onnx(policy, path, obs, *, spec=None, max_abs_tol=1e-5):
    import onnxruntime as ort
    from flashmimic.robots import from_cfg

    x = obs[:128].detach().cpu()
    s = from_cfg(spec) if spec is not None else None
    allowed_dims = (s.actor_dim, s.actor_dim + 121) if s is not None else (1749, 1870, 1545, 1666)
    if x.ndim != 2 or x.shape[0] != 128 or x.shape[1] not in allowed_dims:
        raise ValueError(f"128 raw observations in {allowed_dims} required, got {tuple(x.shape)}")
    policy = policy.cpu().eval()
    torch.onnx.export(
        policy, (x[:1],), str(path), opset_version=17, dynamo=False,
        input_names=["obs"], output_names=["actions"],
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    if s is not None and (
        session.get_inputs()[0].shape != [1, int(x.shape[1])]
        or session.get_outputs()[0].shape != [1, s.dof]
    ):
        raise ValueError("exported ONNX shape mismatch")
    with torch.no_grad():
        error = max(
            float(np.abs(session.run(None, {"obs": row.numpy()})[0] - policy(row).numpy()).max())
            for row in x.split(1)
        )
    if not np.isfinite(error) or error >= float(max_abs_tol):
        raise ValueError(error)
    return error
