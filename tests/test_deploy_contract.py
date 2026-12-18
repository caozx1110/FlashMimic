"""Physical, numerical, safety, binary codec, and ONNX parity contract tests for G1 deployment."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from analyze_real_g1_log import compute_psd_band_fractions  # noqa: E402
from export_onnx import (  # noqa: E402
    DeterministicPolicyExportModule,
    DeterministicPolicyWithDecoderExportModule,
    FrozenEmpiricalNorm,
    _export_onnx_static,
    _verify_onnx_parity,
)
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FlashMimicActionDecoder,
    FlashMimicObsBuilder,
    G1_HW_TORQUE_LIMIT_SDK,
    JOINT_TO_POLICY_ARR,
    POLICY_TO_JOINT_ARR,
    SLICE_ACTIONS,
    SLICE_BASE_ANG_VEL,
    SLICE_GRAVITY_DIR,
    SLICE_ROOT_ROTATION,
    SONIC_ACTION_SCALE_POLICY,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_IDS_MAP,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    SONIC_JOINT_TO_POLICY,
    SONIC_KD_SDK,
    SONIC_KP_SDK,
    SONIC_POLICY_JOINT_ORDER,
    estimate_pd_torque_sdk,
    quat_mul,
    quat_normalize,
    read_motion_pack_bin,
    write_motion_pack_bin,
)
from flashmimic.algorithms.actors import build_resrms_actor  # noqa: E402


def test_joint_permutation_matches_unitree_rl_lab_and_roundtrips() -> None:
    expected_unitree_ids = (
        0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
        16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
    )
    assert SONIC_JOINT_IDS_MAP == expected_unitree_ids
    assert len(SONIC_JOINT_ORDER) == 29
    assert len(SONIC_POLICY_JOINT_ORDER) == 29
    x_sdk = np.arange(29, dtype=np.float32)
    x_pol = x_sdk[POLICY_TO_JOINT_ARR]
    x_back = x_pol[JOINT_TO_POLICY_ARR]
    np.testing.assert_array_equal(x_back, x_sdk)
    for sdk_id, name in enumerate(SONIC_JOINT_ORDER):
        assert SONIC_POLICY_JOINT_ORDER[SONIC_JOINT_TO_POLICY[sdk_id]] == name


def test_imu_t0_yaw_alignment_invariance_and_gravity_preservation() -> None:
    """Rotating initial robot + trajectory by arbitrary world yaw must leave obs identical."""
    rng = np.random.default_rng(7)
    q_ref_0 = quat_normalize(np.asarray([0.96, 0.05, -0.08, 0.26], dtype=np.float32))
    q_ref_1 = quat_normalize(np.asarray([0.92, -0.04, 0.06, 0.38], dtype=np.float32))
    q_rob_0 = quat_normalize(np.asarray([0.95, 0.07, -0.06, 0.29], dtype=np.float32))
    q_rob_1 = quat_normalize(np.asarray([0.91, -0.02, 0.09, 0.40], dtype=np.float32))
    ang_vel = np.asarray([0.12, -0.34, 0.56], dtype=np.float32)
    q_sdk = SONIC_DEFAULT_JOINT_POS_SDK + rng.uniform(-0.1, 0.1, size=29).astype(np.float32)
    dq_sdk = rng.uniform(-0.5, 0.5, size=29).astype(np.float32)
    ref_q_pol = np.zeros(29, dtype=np.float32)
    goal = np.zeros(730, dtype=np.float32)

    base_builder = FlashMimicObsBuilder(enable_yaw_alignment=True)
    obs0_base = base_builder.reset(
        pelvis_quat_wxyz=q_rob_0,
        pelvis_ang_vel_b=ang_vel,
        joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk,
        ref_root_quat_wxyz=q_ref_0,
        ref_joint_pos_policy=ref_q_pol,
        goal_vec=goal,
    )
    obs1_base = base_builder.update(
        pelvis_quat_wxyz=q_rob_1,
        pelvis_ang_vel_b=ang_vel,
        joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk,
        last_physical_action_policy=np.zeros(29, dtype=np.float32),
        ref_root_quat_wxyz=q_ref_1,
        ref_joint_pos_policy=ref_q_pol,
        goal_vec=goal,
    )

    for yaw_deg in (-145.0, -90.0, 37.5, 73.0, 179.0):
        half = 0.5 * math.radians(yaw_deg)
        q_z = np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)
        rot_builder = FlashMimicObsBuilder(enable_yaw_alignment=True)
        obs0_rot = rot_builder.reset(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_0),
            pelvis_ang_vel_b=ang_vel,
            joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk,
            ref_root_quat_wxyz=q_ref_0,
            ref_joint_pos_policy=ref_q_pol,
            goal_vec=goal,
        )
        obs1_rot = rot_builder.update(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_1),
            pelvis_ang_vel_b=ang_vel,
            joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk,
            last_physical_action_policy=np.zeros(29, dtype=np.float32),
            ref_root_quat_wxyz=q_ref_1,
            ref_joint_pos_policy=ref_q_pol,
            goal_vec=goal,
        )
        np.testing.assert_allclose(obs0_rot[SLICE_GRAVITY_DIR], obs0_base[SLICE_GRAVITY_DIR], atol=1e-5)
        np.testing.assert_allclose(obs0_rot[SLICE_ROOT_ROTATION], obs0_base[SLICE_ROOT_ROTATION], atol=1e-5)
        np.testing.assert_allclose(obs1_rot[SLICE_GRAVITY_DIR], obs1_base[SLICE_GRAVITY_DIR], atol=1e-5)
        np.testing.assert_allclose(obs1_rot[SLICE_ROOT_ROTATION], obs1_base[SLICE_ROOT_ROTATION], atol=1e-5)


def test_history_backfill_and_chronological_order() -> None:
    builder = FlashMimicObsBuilder(enable_yaw_alignment=False)
    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    zeros29 = np.zeros(29, dtype=np.float32)
    goal = np.zeros(730, dtype=np.float32)

    obs0 = builder.reset(
        pelvis_quat_wxyz=q_id,
        pelvis_ang_vel_b=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
        joint_vel_sdk=zeros29,
        ref_root_quat_wxyz=q_id,
        ref_joint_pos_policy=zeros29,
        goal_vec=goal,
    )
    assert obs0.shape == (ACTOR_OBS_DIM,)
    w_hist0 = obs0[SLICE_BASE_ANG_VEL].reshape(10, 3)
    np.testing.assert_allclose(w_hist0, np.tile([1.0, 2.0, 3.0], (10, 1)), atol=1e-7)
    np.testing.assert_array_equal(obs0[SLICE_ACTIONS], np.zeros(290, dtype=np.float32))

    for k in range(10, 20):
        obs = builder.update(
            pelvis_quat_wxyz=q_id,
            pelvis_ang_vel_b=np.asarray([float(k), 0.0, 0.0], dtype=np.float32),
            joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
            joint_vel_sdk=zeros29,
            last_physical_action_policy=np.full(29, float(k), dtype=np.float32),
            ref_root_quat_wxyz=q_id,
            ref_joint_pos_policy=zeros29,
            goal_vec=goal,
        )
    w_hist = obs[SLICE_BASE_ANG_VEL].reshape(10, 3)
    np.testing.assert_allclose(w_hist[:, 0], np.arange(10, 20, dtype=np.float32), atol=1e-7)

    obs_clip = builder.update(
        pelvis_quat_wxyz=q_id,
        pelvis_ang_vel_b=np.zeros(3, dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
        joint_vel_sdk=zeros29,
        last_physical_action_policy=np.full(29, 25.0, dtype=np.float32),
        ref_root_quat_wxyz=q_id,
        ref_joint_pos_policy=zeros29,
        goal_vec=goal,
    )
    a_hist = obs_clip[SLICE_ACTIONS].reshape(10, 29)
    np.testing.assert_allclose(a_hist[-1], np.full(29, 20.0, dtype=np.float32), atol=1e-7)


def test_action_decoder_soft_knee_vff_and_hardware_safety_guards() -> None:
    cfg = ActionDecoderConfig(
        normalized_action_mode="reference_residual",
        normalized_action_gain=2.25,
        normalized_action_gain_max=4.5,
        reference_velocity_feedforward=0.0637,
        action_clip_value=20.0,
    )
    dec = FlashMimicActionDecoder(cfg)
    q_ref_pol = np.full(29, 0.25, dtype=np.float32)
    dq_ref_next_pol = np.full(29, 1.5, dtype=np.float32)
    a = np.full(29, 0.5, dtype=np.float32)
    out = dec.decode(a, ref_joint_pos_policy=q_ref_pol, ref_joint_vel_next_policy=dq_ref_next_pol)

    expected_q_pol = q_ref_pol + 0.0637 * dq_ref_next_pol + SONIC_ACTION_SCALE_POLICY * (2.25 * 0.5 + 2.25 * 0.125)
    np.testing.assert_allclose(out.joint_pos_target_policy, expected_q_pol, atol=1e-5)

    safe_cfg = ActionDecoderConfig(
        normalized_action_mode="reference_residual",
        normalized_action_gain=2.25,
        normalized_action_gain_max=4.5,
        reference_velocity_feedforward=0.0637,
        action_clip_value=20.0,
        enable_joint_limit_clamp=True,
        joint_limit_margin_rad=0.02,
        enable_torque_guard=True,
        torque_guard_ratio=0.90,
        use_hw_88nm_hip_pitch_limit=True,
    )
    safe_dec = FlashMimicActionDecoder(safe_cfg)
    q_cur = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    dq_cur = np.zeros(29, dtype=np.float32)
    safe_out = safe_dec.decode(
        np.ones(29, dtype=np.float32),
        ref_joint_pos_policy=np.full(29, 3.0, dtype=np.float32),
        ref_joint_vel_next_policy=np.zeros(29, dtype=np.float32),
        current_joint_pos_sdk=q_cur,
        current_joint_vel_sdk=dq_cur,
    )
    assert safe_out.safety_clamped is True
    assert bool(np.all(safe_out.joint_pos_target_sdk >= SONIC_JOINT_LIMIT_LOW_SDK + 0.02 - 1e-5))
    assert bool(np.all(safe_out.joint_pos_target_sdk <= SONIC_JOINT_LIMIT_HIGH_SDK - 0.02 + 1e-5))
    tau = estimate_pd_torque_sdk(
        safe_out.joint_pos_target_sdk,
        q_cur,
        dq_cur,
        kp_sdk=SONIC_KP_SDK,
        kd_sdk=SONIC_KD_SDK,
        torque_limit_sdk=G1_HW_TORQUE_LIMIT_SDK,
    )
    assert bool(np.all(np.abs(tau) <= 0.90 * G1_HW_TORQUE_LIMIT_SDK + 1e-3))


def test_motion_pack_binary_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    t_len = 64
    q = rng.standard_normal((t_len, 29)).astype(np.float32)
    dq = rng.standard_normal((t_len, 29)).astype(np.float32)
    quat = quat_normalize(rng.standard_normal((t_len, 4)).astype(np.float32))
    goal = rng.standard_normal((t_len, 730)).astype(np.float32)

    bin_path = tmp_path / "clip.bin"
    write_motion_pack_bin(
        bin_path,
        q_ref_policy=q,
        dq_ref_policy=dq,
        root_quat_ref_wxyz=quat,
        goal_vec=goal,
        fps=50.0,
        safe_lead_in_frames=75,
    )
    loaded = read_motion_pack_bin(bin_path)
    assert loaded.num_frames == t_len
    assert loaded.fps == 50.0
    assert loaded.safe_lead_in_frames == 75
    np.testing.assert_array_equal(loaded.q_ref_policy, q)
    np.testing.assert_array_equal(loaded.dq_ref_policy, dq)
    np.testing.assert_array_equal(loaded.root_quat_ref_wxyz, quat)
    np.testing.assert_array_equal(loaded.goal_vec, goal)


def test_fft_psd_band_energy_analytical_two_tone() -> None:
    fs = 50.0
    t = np.arange(2000, dtype=np.float64) / fs
    sig = 3.0 * np.sin(2.0 * math.pi * 2.0 * t) + 1.0 * np.sin(2.0 * math.pi * 15.0 * t)
    psd = compute_psd_band_fractions(sig[:, None], fs)
    assert abs(psd["lt_5hz_ratio"] - 0.90) < 0.01, psd
    assert abs(psd["gt_10hz_ratio"] - 0.10) < 0.01, psd
    assert psd["band_5_10hz_ratio"] < 0.005, psd


def test_onnx_static_export_and_gate1_parity(tmp_path: Path) -> None:
    """Export a 1749D->29D SimBaV2 ResRMS actor to ONNX and verify Gate 1 parity < 1e-5."""
    torch.manual_seed(101)
    actor = build_resrms_actor(
        obs_dim=ACTOR_OBS_DIM,
        action_dim=29,
        device="cpu",
        goal_dim=730,
        hidden_dim=128,
        num_blocks=2,
        hyperspherical_norm=True,
    )
    actor.eval()
    obs_norm = FrozenEmpiricalNorm(
        mean=torch.randn(1, ACTOR_OBS_DIM, dtype=torch.float32) * 0.1,
        std=torch.rand(1, ACTOR_OBS_DIM, dtype=torch.float32) + 0.5,
        eps=1e-2,
    ).eval()

    policy_mod = DeterministicPolicyExportModule(actor, obs_norm).eval()
    dummy = torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32)
    policy_onnx = tmp_path / "policy.onnx"
    _export_onnx_static(
        policy_mod,
        dummy,
        policy_onnx,
        input_names=["obs"],
        output_names=["actions"],
        opset=17,
    )
    parity = _verify_onnx_parity(policy_mod, policy_onnx, num_samples=16, multi_output=False)
    assert parity["gate1_random_pass"] is True
    assert parity["max_abs_err"]["actions"] < 1e-5

    dec_mod = DeterministicPolicyWithDecoderExportModule(
        actor, obs_norm, ActionDecoderConfig()
    ).eval()
    dec_onnx = tmp_path / "policy_with_decoder.onnx"
    _export_onnx_static(
        dec_mod,
        dummy,
        dec_onnx,
        input_names=["obs"],
        output_names=["actions", "q_target_sdk", "physical_action_policy"],
        opset=17,
    )
    dec_parity = _verify_onnx_parity(dec_mod, dec_onnx, num_samples=16, multi_output=True)
    assert dec_parity["gate1_random_pass"] is True
    assert dec_parity["max_abs_err"]["q_target_sdk"] < 1e-5
