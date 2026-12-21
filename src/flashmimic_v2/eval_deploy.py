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


def export_onnx(policy, path, obs):
    import onnxruntime as ort

    x = obs[:128].detach().cpu()
    if x.shape != (128, 1749):
        raise ValueError("128 raw observations required")
    policy = policy.cpu().eval()
    torch.onnx.export(
        policy,
        x[:1],
        path,
        opset_version=17,
        dynamo=False,
        input_names=["obs"],
        output_names=["actions"],
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        error = max(
            float(np.abs(session.run(None, {"obs": row.numpy()})[0] - policy(row).numpy()).max())
            for row in x.split(1)
        )
    if not np.isfinite(error) or error >= 1e-5:
        raise ValueError(error)
    return error
