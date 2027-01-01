"""Unit tests for shared CPU MuJoCo Sim2Sim stepping core & optional Viser interactive viewer."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"


def _write_minimal_g1_xml(xml_path: Path) -> Path:
    """Create a self-contained 29-DoF Unitree G1 MuJoCo XML (no external STL files needed)."""
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from flashmimic_contract import (
        SONIC_JOINT_LIMIT_HIGH_SDK,
        SONIC_JOINT_LIMIT_LOW_SDK,
        SONIC_JOINT_ORDER,
        SONIC_KD_SDK,
        SONIC_KP_SDK,
        SONIC_TORQUE_LIMIT_SDK,
    )

    body_names = [
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
        "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
        "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "torso_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
    ]
    bodies_xml = []
    actuators_xml = []
    for idx, (jname, bname) in enumerate(zip(SONIC_JOINT_ORDER, body_names, strict=True)):
        lo = float(SONIC_JOINT_LIMIT_LOW_SDK[idx])
        hi = float(SONIC_JOINT_LIMIT_HIGH_SDK[idx])
        kp = float(SONIC_KP_SDK[idx])
        kd = float(SONIC_KD_SDK[idx])
        tau = float(SONIC_TORQUE_LIMIT_SDK[idx])
        bodies_xml.append(
            f'      <body name="{bname}" pos="0 0 0">'
            f'<inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>'
            f'<joint name="{jname}" axis="0 1 0" armature="0.025" range="{lo} {hi}" limited="true"/>'
            f'<geom type="sphere" size="0.03" contype="0" conaffinity="0"/>'
            f"</body>"
        )
        actuators_xml.append(
            f'    <position name="{jname}" joint="{jname}" kp="{kp}" kv="{kd}" '
            f'forcerange="{-tau} {tau}" forcelimited="true"/>'
        )

    xml = f"""<mujoco model="g1_test">
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="pelvis" pos="0 0 0.80">
      <inertial pos="0 0 0" mass="4.34" diaginertia="0.05 0.05 0.05"/>
      <freejoint name="root"/>
      <geom name="head_collision" type="sphere" pos="0 0 0.5" size="0.08" contype="0" conaffinity="0"/>
{chr(10).join(bodies_xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(actuators_xml)}
  </actuator>
</mujoco>
"""
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def _write_constant_zero_onnx(
    onnx_path: Path,
    *,
    future_frame_offsets: list[int] | None = None,
) -> Path:
    """Export a pure-ONNX zero-output model [1, 1749] -> [1, 29] without importing torch."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    obs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 1749])
    act = helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])
    # Multiply first 29 obs elements by 0.0 so ONNXRuntime runs a real op graph.
    zero_w = helper.make_tensor("zero_w", TensorProto.FLOAT, [1749, 29], [0.0] * (1749 * 29))
    node = helper.make_node("MatMul", ["obs", "zero_w"], ["actions"])
    graph = helper.make_graph([node], "zero_policy", [obs], [act], initializer=[zero_w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    offs = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50] if future_frame_offsets is None else list(future_frame_offsets)
    for k, v in (("control_dt", "0.02"), ("future_frame_offsets", json.dumps(offs))):
        prop = model.metadata_props.add()
        prop.key = k
        prop.value = v
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(onnx_path))
    return onnx_path


def _write_synthetic_motion_pair(
    out_dir: Path,
    name: str = "01_test_clip",
    num_frames: int = 30,
    *,
    future_frame_offsets: list[int] | None = None,
) -> tuple[Path, Path]:
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from flashmimic_contract import (
        POLICY_TO_JOINT_ARR,
        SONIC_DEFAULT_JOINT_POS_SDK,
        compute_supermimic_goal_sequence,
        write_motion_pack_bin,
    )

    offs = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50] if future_frame_offsets is None else list(future_frame_offsets)
    out_dir.mkdir(parents=True, exist_ok=True)
    root_pos = np.tile(np.asarray([0.0, 0.0, 0.80], dtype=np.float32), (num_frames, 1))
    root_quat = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1))
    root_lv = np.zeros((num_frames, 3), dtype=np.float32)
    root_av = np.zeros((num_frames, 3), dtype=np.float32)
    q_sdk = np.tile(SONIC_DEFAULT_JOINT_POS_SDK, (num_frames, 1))
    dq_sdk = np.zeros((num_frames, 29), dtype=np.float32)
    q_pol = q_sdk[:, POLICY_TO_JOINT_ARR].copy()
    dq_pol = dq_sdk[:, POLICY_TO_JOINT_ARR].copy()
    goal = compute_supermimic_goal_sequence(
        root_pos, root_quat, root_lv, root_av, q_pol, dq_pol, future_frame_offsets=offs
    )

    bin_path = out_dir / f"{name}.bin"
    npz_path = out_dir / f"{name}.npz"
    write_motion_pack_bin(
        bin_path,
        q_ref_policy=q_pol,
        dq_ref_policy=dq_pol,
        root_quat_ref_wxyz=root_quat,
        goal_vec=goal,
        fps=50.0,
        safe_lead_in_frames=50,
        future_frame_offsets=offs,
    )
    np.savez(
        npz_path,
        root_pos_ref=root_pos,
        root_quat_ref=root_quat,
        root_lin_vel_ref=root_lv,
        root_ang_vel_ref=root_av,
        q_ref_sdk=q_sdk,
        dq_ref_sdk=dq_sdk,
        goal_vec=goal,
        future_frame_offsets=np.asarray(offs, dtype=np.int32),
        fps=np.float32(50.0),
    )
    return bin_path, npz_path


def test_viser_zero_trust_import_isolation_and_cli_parsing() -> None:
    """Pure subprocess proves deploy/sim2sim_viser.py never imports torch/unilab/warp/tkinter."""
    probe = (
        f"import sys; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
        "import sim2sim_viser as v; "
        "v.assert_runtime(); "
        "p = v.build_arg_parser(); "
        "args = p.parse_args(['--host', '127.0.0.1', '--port', '8089', "
        "'--onnx', 'p.onnx', '--deploy-yaml', 'd.yaml', '--motion', 'm.bin', '--robot-xml', 'r.xml']); "
        "assert args.host == '127.0.0.1' and args.port == 8089; "
        "assert str(args.onnx) == 'p.onnx' and str(args.deploy_yaml) == 'd.yaml'; "
        "assert str(args.motion) == 'm.bin' and str(args.robot_xml) == 'r.xml'; "
        "print('ZERO_TRUST_CLI_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "ZERO_TRUST_CLI_OK" in proc.stdout, proc.stderr

    # Injecting any forbidden module must trigger RuntimeError immediately.
    for mod in ("torch", "unilab", "unisim", "mjwarp", "mujoco_warp", "warp", "tkinter", "mujoco.viewer"):
        bad_probe = (
            f"import sys; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
            "import sim2sim_viser as v; "
            f"sys.modules[{mod!r}] = object(); "
            "v.assert_runtime()"
        )
        res = subprocess.run([sys.executable, "-c", bad_probe], capture_output=True, text=True, check=False)
        assert res.returncode != 0 and mod in res.stderr


def test_shared_stepping_core_bit_identical_between_offline_and_viser(tmp_path: Path) -> None:
    """Offline sim2sim_mujoco and interactive sim2sim_viser execute the EXACT same stepping core."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    xml_path = _write_minimal_g1_xml(tmp_path / "g1_min.xml")
    onnx_path = _write_constant_zero_onnx(tmp_path / "bundle/exported/policy.onnx")
    deploy_yaml = tmp_path / "bundle/params/deploy.yaml"
    deploy_yaml.parent.mkdir(parents=True, exist_ok=True)
    template = (REPO_ROOT / "deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml").read_text(encoding="utf-8")
    deploy_yaml.write_text(template, encoding="utf-8")
    bin_path, npz_path = _write_synthetic_motion_pair(tmp_path / "motions", "01_walk", num_frames=20)

    # Run BOTH sim2sim_mujoco.run_single_clip_sim2sim and sim2sim_viser.InteractiveSim2SimPlayer
    # inside a clean zero-trust subprocess (no torch imported in this process).
    probe = f"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {str(DEPLOY_DIR)!r})
import mujoco
import sim2sim_mujoco as off
import sim2sim_viser as vis
from analyze_real_g1_log import load_telemetry_csv

xml_p = Path({str(xml_path)!r})
onnx_p = Path({str(onnx_path)!r})
yaml_p = Path({str(deploy_yaml)!r})
bin_p = Path({str(bin_path)!r})
npz_p = Path({str(npz_path)!r})
out_off = Path({str(tmp_path / 'off.csv')!r})
telem_dir = Path({str(tmp_path / 'vis_telem')!r})

# 1. Offline sim2sim_mujoco rollout with +73 deg yaw and external +Y push at step 10.
cfg, def_sdk, kp_sdk, kd_sdk = off._load_decoder_from_deploy_yaml(yaml_p)
model = mujoco.MjModel.from_xml_path(str(xml_p))
sess = off._create_ort_session(onnx_p)
res_off = off.run_single_clip_sim2sim(
    model, sess, cfg, def_sdk, kp_sdk, kd_sdk,
    bin_path=bin_p, npz_path=npz_p, telemetry_csv_path=out_off,
    label='parity', init_yaw_offset_deg=73.0,
    push_step=10, push_delta_vel_world=(0.0, 0.5, 0.0),
)
assert res_off['completed_full_clip'] is True, res_off

# 2. Interactive Viser player rollout with identical yaw + push + CSV recording.
motions, idx = vis.discover_motions(bin_p)
player = vis.InteractiveSim2SimPlayer(
    onnx_path=onnx_p, deploy_yaml=yaml_p, motions=motions, initial_index=idx,
    robot_xml=xml_p, yaw_deg=73.0, telemetry_dir=telem_dir,
)
player.command('record', True)
for i in range(player.clip.num_frames):
    if i == 10:
        player.command('push', '+Y')
    step_res = player.step()
    assert not step_res.terminated
vis_csv = player.flush_telemetry()
assert vis_csv is not None and vis_csv.is_file()

off_data = load_telemetry_csv(out_off)
vis_data = load_telemetry_csv(vis_csv)
for field in off_data.keys() - {{'infer_ms'}}:
    np.testing.assert_array_equal(off_data[field], vis_data[field])

# 3. CLI --headless-steps end-to-end check.
rc = vis.main([
    '--onnx', str(onnx_p), '--deploy-yaml', str(yaml_p),
    '--motion', str(bin_p), '--robot-xml', str(xml_p),
    '--headless-steps', '10',
])
assert rc == 0
print('BIT_IDENTICAL_OK')
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "BIT_IDENTICAL_OK" in proc.stdout, proc.stdout + proc.stderr


def test_viser_motion_discovery_webscene_and_panel_commands(tmp_path: Path) -> None:
    """Verify motion discovery, WebScene skeleton overlay, camera non-fighting, and GUI command queue."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    xml_path = _write_minimal_g1_xml(tmp_path / "g1_min.xml")
    onnx_path = _write_constant_zero_onnx(tmp_path / "bundle/exported/policy.onnx")
    deploy_yaml = tmp_path / "bundle/params/deploy.yaml"
    deploy_yaml.parent.mkdir(parents=True, exist_ok=True)
    deploy_yaml.write_text(
        (REPO_ROOT / "deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    mdir = tmp_path / "motions"
    b0, n0 = _write_synthetic_motion_pair(mdir, "01_first", num_frames=16)
    b1, n1 = _write_synthetic_motion_pair(mdir, "02_second", num_frames=16)
    manifest = {
        "fps": 50,
        "clips": [
            {"name": "01_first", "bin_file": b0.name, "npz_file": n0.name, "duration_s": 0.32},
            {"name": "02_second", "bin_file": b1.name, "npz_file": n1.name, "duration_s": 0.32},
        ],
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Run inside clean subprocess to satisfy zero-trust guard even when pytest loaded torch elsewhere.
    probe = f"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import numpy as np
sys.path.insert(0, {str(DEPLOY_DIR)!r})
import sim2sim_viser as vis

mdir = Path({str(mdir)!r})
entries, idx = vis.discover_motions(mdir / 'manifest.json')
assert len(entries) == 2 and idx == 0
entries2, idx2 = vis.discover_motions(Path('02_second'), motions_dir=mdir)
assert idx2 == 1 and entries2[1].name == '02_second'
# Standalone .npz discovery works without .bin too.
n_only = mdir / 'standalone.npz'
n_only.write_bytes((mdir / '01_first.npz').read_bytes())
entries3, idx3 = vis.discover_motions(n_only)
assert len(entries3) == 1 and entries3[0].bin_path is None and entries3[0].npz_path == n_only

player = vis.InteractiveSim2SimPlayer(
    onnx_path=Path({str(onnx_path)!r}),
    deploy_yaml=Path({str(deploy_yaml)!r}),
    motions=entries,
    initial_index=0,
    robot_xml=Path({str(xml_path)!r}),
)

# Command queue tests (play/pause, reset, clip switching, reference overlay, push).
panel = vis.WebPanel.__new__(vis.WebPanel)
panel.commands = vis.Queue()
panel.labels = ['00  01_first', '01  02_second']
panel.clip = SimpleNamespace(value=panel.labels[0])
panel.commands.put(('pause', None))
panel.commands.put(('move', 1))
panel.commands.put(('reference_mode', 'side'))
panel.commands.put(('push', '+X'))
panel.dispatch(player)
assert player.paused is True
assert player.index == 1 and panel.clip.value == panel.labels[1]
assert player.reference_mode == 'side'
assert player.pending_push_key == '+X'

# Reference skeleton geometry & telemetry HTML.
path = vis.compute_reference_pose(player)
assert path.shape[1] == 3
links, joints, heading = vis.compute_reference_skeleton(player.ref_data)
assert links.shape == (14, 2, 3)
assert joints.shape == (15, 3)
assert heading.shape == (3, 2, 3)
html = vis.render_telemetry_html(player)
assert 'Paused' in html and 'Joint qRMSE' in html

# Mocked WebScene camera non-fighting & visibility toggles (skip only if trimesh missing).
try:
    import trimesh  # noqa: F401
    scene = Mock()
    for fn in (scene.add_line_segments, scene.add_frame, scene.add_point_cloud, scene.add_grid):
        fn.side_effect = lambda *a, **kw: SimpleNamespace()
    server = SimpleNamespace(scene=scene, on_client_connect=Mock(), atomic=Mock(side_effect=nullcontext))
    ws = vis.WebScene(server, player)
    assert ws.links.visible is True
    player.command('reference_mode', 'off')
    ws.update(player)
    assert ws.links.visible is False and ws.joints.visible is False
except ImportError:
    pass

print('VISER_UI_OK')
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "VISER_UI_OK" in proc.stdout, proc.stdout + proc.stderr


def test_p1_4_and_p2_2_gate3_push_safety_orientation_and_viser_manifest_checks(tmp_path: Path) -> None:
    """Reproduce & prove fixes for all P1-4 Gate 3 integrity gaps and P2-2 Viser manifest/warning checks."""
    import hashlib
    import yaml

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    offs = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    xml_path = _write_minimal_g1_xml(tmp_path / "g1_min.xml")
    bundle_dir = tmp_path / "bundle"
    _write_constant_zero_onnx(bundle_dir / "exported/policy.onnx", future_frame_offsets=offs)
    deploy_yaml = bundle_dir / "params/deploy.yaml"
    deploy_yaml.parent.mkdir(parents=True, exist_ok=True)
    template_text = (REPO_ROOT / "deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml").read_text(encoding="utf-8")
    deploy_yaml.write_text(template_text, encoding="utf-8")

    mdir = tmp_path / "motions"
    b0, n0 = _write_synthetic_motion_pair(mdir, "01_walk", num_frames=20, future_frame_offsets=offs)
    manifest = {
        "fps": 50.0,
        "future_frame_offsets": offs,
        "clips": [
            {
                "name": "01_walk",
                "bin_file": b0.name,
                "npz_file": n0.name,
                "bin_sha256": _sha(b0),
                "npz_sha256": _sha(n0),
                "num_frames": 20,
                "duration_s": 0.4,
            }
        ],
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. P1-4a: 20-frame clip with push at step 100 -> push never delivered -> gate3_push3dir_all_pass MUST be False & rc != 0.
    out_short = tmp_path / "out_short"
    proc_short = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_mujoco.py"),
            "--policy-dir", str(bundle_dir),
            "--motion-dir", str(mdir),
            "--scene-xml", str(xml_path),
            "--mesh-dir", str(tmp_path),
            "--push-clip", "01_walk",
            "--latency-iters", "5",
            "--output-dir", str(out_short),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_short.returncode == 1, f"Expected non-zero exit when push was never delivered: {proc_short.stdout}\n{proc_short.stderr}"
    res_short = json.loads((out_short / "sim2sim_results.json").read_text(encoding="utf-8"))
    assert res_short["gate3_push3dir_all_pass"] is False
    assert res_short["gate3_push3dir_status"] == "incomplete"
    assert res_short["gate3_safety_guard_status"] == "configured_orientation_only"
    assert "[Sim2Sim-Summary] raw=" in proc_short.stdout and "configured=" in proc_short.stdout
    assert all(r["push_delivered"] is False and r["push_test_passed"] is False for r in res_short["push_recovery_tests"])

    # 2. P1-4b: Disabling ALL safety guards (clamp, torque, orientation) MUST score failed_missing_guards.
    bundle_dis = tmp_path / "bundle_disabled_safe"
    _write_constant_zero_onnx(bundle_dis / "exported/policy.onnx", future_frame_offsets=offs)
    dis_doc = yaml.safe_load(template_text)
    dis_doc["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] = False
    dis_doc["flashmimic_decoder"]["safety"]["enable_torque_guard"] = False
    dis_doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] = 0.0
    (bundle_dis / "params").mkdir(parents=True, exist_ok=True)
    (bundle_dis / "params/deploy.yaml").write_text(yaml.safe_dump(dis_doc, sort_keys=False), encoding="utf-8")
    out_dis = tmp_path / "out_disabled_safe"
    proc_dis = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_mujoco.py"),
            "--policy-dir", str(bundle_dis),
            "--motion-dir", str(mdir),
            "--scene-xml", str(xml_path),
            "--mesh-dir", str(tmp_path),
            "--push-clip", "01_walk",
            "--latency-iters", "5",
            "--output-dir", str(out_dis),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_dis.returncode == 1
    res_dis = json.loads((out_dis / "sim2sim_results.json").read_text(encoding="utf-8"))
    assert res_dis["gate3_safety_guard_status"] == "failed_missing_guards"
    assert res_dis["gate3_safety_guard_all_pass"] is False

    # 2b. Omitting flashmimic_decoder.safety entirely falls back to safe Mode 5 defaults (clamp=True, torque=True),
    #     matching State_FlashMimic.cpp & --verify-deploy-yaml identically.
    bundle_nosafe = tmp_path / "bundle_nosafe"
    _write_constant_zero_onnx(bundle_nosafe / "exported/policy.onnx", future_frame_offsets=offs)
    nosafe_doc = yaml.safe_load(template_text)
    nosafe_doc["flashmimic_decoder"].pop("safety", None)
    (bundle_nosafe / "params").mkdir(parents=True, exist_ok=True)
    (bundle_nosafe / "params/deploy.yaml").write_text(yaml.safe_dump(nosafe_doc, sort_keys=False), encoding="utf-8")
    probe_nosafe = subprocess.run(
        [
            sys.executable, "-c",
            f"import sys; from pathlib import Path; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
            "import sim2sim_core as sc; "
            f"cfg, _, _, _ = sc.load_decoder_from_deploy_yaml(Path({str(bundle_nosafe / 'params/deploy.yaml')!r})); "
            "assert cfg.enable_joint_limit_clamp is True and cfg.enable_torque_guard is True; "
            "assert abs(float(cfg.bad_orientation_limit_rad) - 1.0) < 1e-6; "
            "print('OMITTED_SAFETY_FALLBACK_OK')",
        ],
        capture_output=True, text=True, check=False,
    )
    assert probe_nosafe.returncode == 0 and "OMITTED_SAFETY_FALLBACK_OK" in probe_nosafe.stdout, probe_nosafe.stderr

    # 3. P1-4c: bad_orientation_limit_rad=0.0001 MUST trigger pre-inference bad_orientation_fault in BOTH mujoco & viser!
    bundle_ori = tmp_path / "bundle_ori"
    _write_constant_zero_onnx(bundle_ori / "exported/policy.onnx", future_frame_offsets=offs)
    ori_doc = yaml.safe_load(template_text)
    ori_doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] = 0.0001
    (bundle_ori / "params").mkdir(parents=True, exist_ok=True)
    (bundle_ori / "params/deploy.yaml").write_text(yaml.safe_dump(ori_doc, sort_keys=False), encoding="utf-8")
    # Build a tilted motion clip (frame 0 tilted 10 deg) so step 0 immediately trips bad_orientation_limit_rad=0.0001.
    mdir_tilt = tmp_path / "motions_tilt"
    b_t, n_t = _write_synthetic_motion_pair(mdir_tilt, "01_tilt", num_frames=20, future_frame_offsets=offs)
    with np.load(n_t, allow_pickle=False) as arc:
        d_t = {k: arc[k].copy() for k in arc.files}
    import math
    ang = math.radians(10.0)
    d_t["root_quat_ref"][:] = np.asarray([math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0], dtype=np.float32)
    np.savez(n_t, **d_t)
    (mdir_tilt / "manifest.json").write_text(
        json.dumps(
            {
                "fps": 50.0,
                "future_frame_offsets": offs,
                "clips": [
                    {
                        "name": "01_tilt",
                        "bin_file": b_t.name,
                        "npz_file": n_t.name,
                        "bin_sha256": _sha(b_t),
                        "npz_sha256": _sha(n_t),
                        "num_frames": 20,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_ori = tmp_path / "out_ori"
    proc_ori_mj = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_mujoco.py"),
            "--policy-dir", str(bundle_ori),
            "--motion-dir", str(mdir_tilt),
            "--scene-xml", str(xml_path),
            "--mesh-dir", str(tmp_path),
            "--safety-guard-mode", "configured-only",
            "--push-clip", "01_tilt",
            "--latency-iters", "5",
            "--output-dir", str(out_ori),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ori_mj.returncode == 1
    res_ori_mj = json.loads((out_ori / "sim2sim_results.json").read_text(encoding="utf-8"))
    assert res_ori_mj["clips"][0]["safety_fault"] is True
    assert "bad_orientation_fault" in res_ori_mj["clips"][0]["termination_reason"]

    proc_ori_vis = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_ori),
            "--motion", str(mdir_tilt),
            "--robot-xml", str(xml_path),
            "--headless-steps", "20",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ori_vis.returncode == 1
    vis_ori = json.loads(proc_ori_vis.stdout)
    assert vis_ori["safety_fault"] is True
    assert "bad_orientation_fault" in vis_ori["reason"]

    # 3b. Disabling orientation guard (bad_orientation_limit_rad=0) allows tilted/flip motions without orientation fault!
    bundle_ori_off = tmp_path / "bundle_ori_off"
    _write_constant_zero_onnx(bundle_ori_off / "exported/policy.onnx", future_frame_offsets=offs)
    ori_off_doc = yaml.safe_load(template_text)
    ori_off_doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] = 0
    (bundle_ori_off / "params").mkdir(parents=True, exist_ok=True)
    (bundle_ori_off / "params/deploy.yaml").write_text(yaml.safe_dump(ori_off_doc, sort_keys=False), encoding="utf-8")
    proc_ori_off = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_ori_off),
            "--motion", str(mdir_tilt),
            "--robot-xml", str(xml_path),
            "--headless-steps", "5",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ori_off.returncode == 0, proc_ori_off.stderr
    assert json.loads(proc_ori_off.stdout)["safety_fault"] is False

    # 3c. Orientation guard stays active even when clamp & torque guard are BOTH disabled (matches State_FlashMimic.cpp!).
    bundle_ori_only = tmp_path / "bundle_ori_only"
    _write_constant_zero_onnx(bundle_ori_only / "exported/policy.onnx", future_frame_offsets=offs)
    ori_only_doc = yaml.safe_load(template_text)
    ori_only_doc["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] = False
    ori_only_doc["flashmimic_decoder"]["safety"]["enable_torque_guard"] = False
    ori_only_doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] = 0.0001
    (bundle_ori_only / "params").mkdir(parents=True, exist_ok=True)
    (bundle_ori_only / "params/deploy.yaml").write_text(yaml.safe_dump(ori_only_doc, sort_keys=False), encoding="utf-8")
    proc_ori_only = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_ori_only),
            "--motion", str(mdir_tilt),
            "--robot-xml", str(xml_path),
            "--headless-steps", "5",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ori_only.returncode == 1, proc_ori_only.stdout
    vis_ori_only = json.loads(proc_ori_only.stdout)
    assert vis_ori_only["safety_fault"] is True and "bad_orientation_fault" in vis_ori_only["reason"]

    # Standalone .bin without manifest.json is allowed in Viser with a clear WARNING (not blocked!).
    proc_standalone = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_dir),
            "--motion", str(b0),
            "--robot-xml", str(xml_path),
            "--headless-steps", "5",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_standalone.returncode == 0, proc_standalone.stderr
    assert "WARNING" in proc_standalone.stderr
    assert json.loads(proc_standalone.stdout)["motion_manifest_verified"] is False

    # 4. P2-2: Mutating manifest future_frame_offsets (last offset 50 -> 55, valid strictly-increasing but mismatched!)
    #    MUST be rejected by sim2sim_viser BEFORE rollout!
    mdir_bad = tmp_path / "motions_bad_off"
    b_b, n_b = _write_synthetic_motion_pair(mdir_bad, "01_walk", num_frames=20, future_frame_offsets=offs)
    bad_offs = list(offs)
    bad_offs[-1] = 55
    (mdir_bad / "manifest.json").write_text(
        json.dumps(
            {
                "fps": 50.0,
                "future_frame_offsets": bad_offs,
                "clips": [
                    {
                        "name": "01_walk",
                        "bin_file": b_b.name,
                        "npz_file": n_b.name,
                        "bin_sha256": _sha(b_b),
                        "npz_sha256": _sha(n_b),
                        "num_frames": 20,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proc_bad_vis = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_dir),
            "--motion", str(mdir_bad),
            "--robot-xml", str(xml_path),
            "--headless-steps", "20",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_bad_vis.returncode == 2, f"Expected pre-rollout rejection (rc=2), got {proc_bad_vis.returncode}: {proc_bad_vis.stdout}\n{proc_bad_vis.stderr}"
    assert "future_frame_offsets" in proc_bad_vis.stderr

    # Valid manifest passes viser with motion_manifest_verified=True.
    proc_ok_vis = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_dir),
            "--motion", str(mdir),
            "--robot-xml", str(xml_path),
            "--headless-steps", "10",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_ok_vis.returncode == 0, proc_ok_vis.stderr
    assert json.loads(proc_ok_vis.stdout)["motion_manifest_verified"] is True

    # Real Viser 1.1.1 server auto-exit must emit ZERO DeprecationWarning anywhere (unfiltered -W error).
    proc_warn = subprocess.run(
        [
            sys.executable, "-W", "error::DeprecationWarning",
            str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir", str(bundle_dir),
            "--motion", str(mdir),
            "--robot-xml", str(xml_path),
            "--host", "127.0.0.1",
            "--port", "0",
            "--auto-exit-seconds", "0.15",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_warn.returncode == 0, f"Viser deprecation warning or startup error:\n{proc_warn.stdout}\n{proc_warn.stderr}"


def test_mesh_free_fallback_empty_mesh_dir_viser_primitives_and_push_clip_fallback(tmp_path: Path) -> None:
    """Verify bundled G1 XML runs mesh-free with Viser primitive rendering and push-clip fallback."""
    import hashlib
    import os

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    offs = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    bundled_scene = REPO_ROOT / "src/flashmimic/assets/g1/scene_flashmimic.xml"
    bundle_dir = tmp_path / "bundle"
    _write_constant_zero_onnx(bundle_dir / "exported/policy.onnx", future_frame_offsets=offs)
    deploy_yaml = bundle_dir / "params/deploy.yaml"
    deploy_yaml.parent.mkdir(parents=True, exist_ok=True)
    deploy_yaml.write_text(
        (REPO_ROOT / "deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    mdir = tmp_path / "motions"
    b0, n0 = _write_synthetic_motion_pair(mdir, "custom_demo_clip", num_frames=16, future_frame_offsets=offs)
    (mdir / "manifest.json").write_text(
        json.dumps(
            {
                "fps": 50.0,
                "future_frame_offsets": offs,
                "clips": [
                    {
                        "name": "custom_demo_clip",
                        "bin_file": b0.name,
                        "npz_file": n0.name,
                        "bin_sha256": _sha(b0),
                        "npz_sha256": _sha(n0),
                        "num_frames": 16,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Isolate HOME / XDG_CACHE_HOME / FLASHMIMIC_G1_MESH_DIR so no host STL cache interferes.
    clean_env = dict(os.environ)
    clean_env["FLASHMIMIC_G1_MESH_DIR"] = ""
    clean_env["HOME"] = str(tmp_path / "empty_home")
    clean_env["XDG_CACHE_HOME"] = str(tmp_path / "empty_cache")

    # 1. Pure zero-trust probe: mesh-free XML compilation, resolve_mesh_dir, and Viser primitive extraction.
    probe = f"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import mujoco
sys.path.insert(0, {str(DEPLOY_DIR)!r})
import sim2sim_core as sc
import sim2sim_viser as vis

sc.assert_zero_trust_imports()
assert sc.resolve_mesh_dir(None) is None
assert sc.resolve_mesh_dir('') is None
assert sc.resolve_mesh_dir('   ') is None

# Local cache discovery via pure filesystem check (still zero-trust, no unilab).
cache_dir = Path({str(tmp_path / 'empty_cache/flashmimic/g1_meshes')!r})
cache_dir.mkdir(parents=True, exist_ok=True)
(cache_dir / 'pelvis.STL').write_bytes(b'solid dummy\\nendsolid dummy\\n')
assert sc.resolve_mesh_dir('') == cache_dir
(cache_dir / 'pelvis.STL').unlink()
assert sc.resolve_mesh_dir('') is None

out_xml = sc.build_native_scene_xml(Path({str(bundled_scene)!r}), '', Path({str(tmp_path / 'mf.xml')!r}))
model = mujoco.MjModel.from_xml_path(str(out_xml))
_, _, kp_sdk, kd_sdk = sc.load_decoder_from_deploy_yaml(Path({str(deploy_yaml)!r}))
sc.verify_mujoco_model_contract(model, kp_sdk, kd_sdk)
count, is_mf = vis.count_renderable_geoms(model)
assert is_mf is True and count >= 30, (count, is_mf)

try:
    import trimesh  # noqa: F401
    meshes = list(vis.extract_visual_meshes(model))
    assert len(meshes) == count
    motions, idx = vis.discover_motions(Path({str(mdir / 'manifest.json')!r}))
    player = vis.InteractiveSim2SimPlayer(
        onnx_path=Path({str(bundle_dir / 'exported/policy.onnx')!r}),
        deploy_yaml=Path({str(deploy_yaml)!r}),
        motions=motions,
        initial_index=idx,
        robot_xml=Path({str(bundled_scene)!r}),
        mesh_dir=None,
        policy_dir=Path({str(bundle_dir)!r}),
        motion_manifest_path=Path({str(mdir / 'manifest.json')!r}),
    )
    scene = Mock()
    for fn in (scene.add_line_segments, scene.add_frame, scene.add_point_cloud, scene.add_grid):
        fn.side_effect = lambda *a, **kw: SimpleNamespace()
    server = SimpleNamespace(scene=scene, on_client_connect=Mock(), atomic=Mock(side_effect=nullcontext))
    ws = vis.WebScene(server, player)
    assert len(ws.bodies) >= 15, len(ws.bodies)
except ImportError:
    pass

sc.assert_zero_trust_imports()
print('MESH_FREE_VISER_OK')
"""
    proc_probe = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert proc_probe.returncode == 0 and "MESH_FREE_VISER_OK" in proc_probe.stdout, (
        proc_probe.stdout + proc_probe.stderr
    )
    assert "Running mesh-free using MJCF primitive geometry" in proc_probe.stderr

    # 2. Viser CLI --headless-steps with bundled scene_flashmimic.xml and empty --mesh-dir "".
    proc_vis = subprocess.run(
        [
            sys.executable,
            str(DEPLOY_DIR / "sim2sim_viser.py"),
            "--policy-dir",
            str(bundle_dir),
            "--motion",
            str(mdir / "manifest.json"),
            "--mesh-dir",
            "",
            "--headless-steps",
            "5",
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert proc_vis.returncode == 0, proc_vis.stdout + proc_vis.stderr
    vis_out = json.loads(proc_vis.stdout)
    assert vis_out["mesh_free"] is True and vis_out["rendered_geom_count"] >= 30
    assert "Running mesh-free using MJCF primitive geometry" in proc_vis.stderr

    # 3. sim2sim_mujoco CLI: empty --mesh-dir "" + omitted --push-clip gracefully falls back to first clip.
    out_fb = tmp_path / "out_fallback"
    proc_fb = subprocess.run(
        [
            sys.executable,
            str(DEPLOY_DIR / "sim2sim_mujoco.py"),
            "--policy-dir",
            str(bundle_dir),
            "--motion-dir",
            str(mdir),
            "--mesh-dir",
            "",
            "--latency-iters",
            "5",
            "--output-dir",
            str(out_fb),
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert "Default push clip '01_walk_turn_steady' not in manifest; using first clip 'custom_demo_clip'" in proc_fb.stdout
    assert "Running mesh-free using MJCF primitive geometry" in proc_fb.stderr
    assert (out_fb / "sim2sim_results.json").is_file()

    # 4. sim2sim_mujoco CLI: explicit unknown --push-clip MUST fail fast with rc=2.
    proc_bad_push = subprocess.run(
        [
            sys.executable,
            str(DEPLOY_DIR / "sim2sim_mujoco.py"),
            "--policy-dir",
            str(bundle_dir),
            "--motion-dir",
            str(mdir),
            "--push-clip",
            "nonexistent_clip",
            "--latency-iters",
            "5",
            "--output-dir",
            str(tmp_path / "out_bad_push"),
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert proc_bad_push.returncode == 2
    assert "nonexistent_clip" in proc_bad_push.stderr


def test_prepare_data_demo_offline_subcommand(tmp_path: Path) -> None:
    """Verify ``flashmimic-prepare-data demo`` builds a valid 3-clip 50 Hz FBM1 pack offline."""
    from flashmimic.data.demo_pack import DEMO_CLIPS, DEFAULT_FUTURE_FRAME_OFFSETS
    from flashmimic.data.motion_store import main as prepare_main

    csv_dir = tmp_path / "csvs" / "g1"
    csv_dir.mkdir(parents=True, exist_ok=True)
    # 30 Hz x 3 s = 90 frames -> ~150 frames at 50 Hz.
    rows = np.zeros((90, 36), dtype=np.float32)
    rows[:, 2] = 0.793
    rows[:, 6] = 1.0  # xyzw identity quaternion
    for _, repo_file, _, _ in DEMO_CLIPS:
        np.savetxt(csv_dir / Path(repo_file).name, rows, delimiter=",", fmt="%.6f")

    out_dir = tmp_path / "demo_out"
    prepare_main(["demo", "--output", str(out_dir), "--csv-dir", str(tmp_path / "csvs"), "--window-frames", "60"])

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["fps"] == pytest.approx(50.0)
    assert manifest["future_frame_offsets"] == list(DEFAULT_FUTURE_FRAME_OFFSETS)
    assert [c["name"] for c in manifest["clips"]] == [c[0] for c in DEMO_CLIPS]
    for entry in manifest["clips"]:
        assert entry["num_frames"] == 60
        assert (out_dir / entry["bin_file"]).is_file()
        assert (out_dir / entry["npz_file"]).is_file()
