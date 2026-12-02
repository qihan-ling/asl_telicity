"""
Tests for features.py and the statistics in 12_03_2025new_svm.py, on synthetic landmark data whose
right answer is known. Each test names the bug from corrections.md that it guards against.

Run from the code/ folder:   python -m pytest tests -q
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import features as F  # noqa: E402

T = 30


# ----------------------------------------------------------------------------------------------
# Synthetic signer
# ----------------------------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot(axis, deg):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = unit(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def make_pose(wrist=(0.62, 0.55, 0.0), elbow=(0.66, 0.68, 0.0), nose=(0.5, 0.2, 0.0), side="right"):
    p = np.zeros((33, 4))
    p[:, 3] = 1.0
    p[F.POSE_NOSE, :3] = nose
    p[F.POSE_L_SHOULDER, :3] = (0.60, 0.40, 0)   # subject's left = image right in a selfie view
    p[F.POSE_R_SHOULDER, :3] = (0.40, 0.40, 0)
    p[F.POSE_L_HIP, :3] = (0.56, 0.80, 0)
    p[F.POSE_R_HIP, :3] = (0.44, 0.80, 0)
    p[F.POSE_L_ELBOW, :3] = (0.70, 0.60, 0)
    p[F.POSE_R_ELBOW, :3] = (0.30, 0.60, 0)
    p[F.POSE_L_WRIST, :3] = (0.70, 0.75, 0)
    p[F.POSE_R_WRIST, :3] = (0.30, 0.75, 0)
    w_i, e_i = (F.POSE_R_WRIST, F.POSE_R_ELBOW) if side == "right" else (F.POSE_L_WRIST, F.POSE_L_ELBOW)
    p[w_i, :3] = wrist
    p[e_i, :3] = elbow
    return p


def make_hand(wrist, finger_dir, side_dir, spread=0.02):
    """21 hand points: fingers along finger_dir, palm width along side_dir."""
    w = np.asarray(wrist, float)
    fd, sd = unit(finger_dir), unit(side_dir)
    h = np.tile(w, (21, 1))
    for k, s in zip(range(1, 21), np.repeat([1.5, 1.0, 0.0, -0.7, -1.4], 4)):
        j = (k - 1) % 4 + 1                    # joint number along the finger
        h[k] = w + fd * (0.04 + 0.015 * j) + sd * spread * s
    h[F.HAND_INDEX_MCP] = w + 0.05 * fd + 0.02 * sd
    h[F.HAND_PINKY_MCP] = w + 0.05 * fd - 0.02 * sd
    return h


def frame(pose, right=None, left=None):
    return {"pose": pose, "right_hand": right, "left_hand": left}


def still_sequence(n=T):
    wrist, elbow = np.array([0.62, 0.55, 0.0]), np.array([0.66, 0.68, 0.0])
    fd = unit(wrist - elbow)
    return [frame(make_pose(wrist, elbow), right=make_hand(wrist, fd, (0, 0, 1))) for _ in range(n)]


def feats(seq, **kw):
    return dict(zip(F.FEATURE_NAMES, F.compute_all_features(seq, **kw)))


# ----------------------------------------------------------------------------------------------
# Bug 1 (your #1): forearm must run elbow -> pose wrist, not elbow -> nose
# ----------------------------------------------------------------------------------------------
def test_forearm_uses_pose_wrist_not_nose():
    seq = still_sequence()
    for i, f in enumerate(seq):  # the head moves a lot; the arm and hand do not
        f["pose"][F.POSE_NOSE, :3] = (0.5 + 0.1 * np.sin(i), 0.2 + 0.05 * np.cos(i), 0)
    normals, forearms = F.orientation_series(F.normalize_landmarks(seq), "right_hand")
    expected = unit(np.array([0.62, 0.55, 0]) - np.array([0.66, 0.68, 0]))
    assert np.allclose(forearms, expected, atol=1e-6)
    r = feats(seq)
    for k in ("max_angle", "sum_angle", "max_rotation", "sum_rotation"):
        assert r[k] == pytest.approx(0, abs=1e-6), k


# ----------------------------------------------------------------------------------------------
# Bug 2 (your #2): shoulder line = mean of the two shoulders
# ----------------------------------------------------------------------------------------------
def test_shoulder_line_is_midpoint():
    P = np.array([make_pose() for _ in range(5)])
    nose_y, shoulder_y, hip_y = F.body_lines(P)
    assert shoulder_y == pytest.approx(0.40)
    assert hip_y == pytest.approx(0.80)
    assert nose_y == pytest.approx(0.20)


def test_region_classification_uses_correct_shoulder_line():
    # wrist at y=0.35: above the shoulders (0.40) -> head; the buggy line (0.60) also said head,
    # but y=0.50 is below the shoulders -> torso (buggy line 0.60 would say head)
    assert F.classify_region(0.35, 0.2, 0.4, 0.8) == "head"
    assert F.classify_region(0.50, 0.2, 0.4, 0.8) == "torso"


# ----------------------------------------------------------------------------------------------
# Correction 3: vertical sign (+ = up) and one-hot setting output
# ----------------------------------------------------------------------------------------------
def test_vertical_movement_up_is_positive_and_one_hot():
    seq = []
    for i in range(T):
        w = np.array([0.5, 0.70 - 0.008 * i, 0.0])  # rises within the torso (0.70 -> 0.47)
        seq.append(frame(make_pose(w, w + (0.04, 0.13, 0)), right=make_hand(w, (0, -1, 0), (1, 0, 0))))
    r = feats(seq)
    assert r["region_torso"] == 1 and r["dim_vertical"] == 1
    assert sum(r[f"region_{x}"] for x in F.FOCUS_REGIONS) == 1
    assert sum(r[f"dim_{x}"] for x in F.DIMENSIONS) == 1
    assert r["best_signed_value"] > 0


# ----------------------------------------------------------------------------------------------
# Correction 4: leaving a region and coming back is not movement inside that region
# ----------------------------------------------------------------------------------------------
def test_revisiting_a_region_does_not_count_the_jump():
    positions = ([(0.30, 0.30, 0)] * 10 + [(0.50, 0.60, 0)] * 10 + [(0.70, 0.30, 0)] * 10)
    seq = [frame(make_pose(np.array(p), np.array(p) + (0.04, 0.13, 0)),
                 right=make_hand(p, (0, -1, 0), (1, 0, 0))) for p in positions]
    r = feats(seq)
    # the hand never moves while inside a region; the old code reported the head-to-head jump (0.4 sideways)
    assert r["best_signed_value"] == pytest.approx(0, abs=1e-9)


# ----------------------------------------------------------------------------------------------
# Correction 5: every row has the same length; missing data -> NaN, not zeros
# ----------------------------------------------------------------------------------------------
def test_feature_vector_length_constant_and_nan_fallback():
    assert len(F.compute_all_features(still_sequence())) == len(F.FEATURE_NAMES)
    no_hands = [frame(make_pose()) for _ in range(T)]
    out = F.compute_all_features(no_hands)
    assert len(out) == len(F.FEATURE_NAMES)
    assert np.isnan(out[:len(F.PHONO_NAMES)]).all()
    out = F.compute_all_features(still_sequence(2)[:1])  # one frame
    assert len(out) == len(F.FEATURE_NAMES) and np.isnan(out).all()
    assert len(F.FEATURE_LABELS) == len(F.FEATURE_NAMES)


# ----------------------------------------------------------------------------------------------
# Correction 8: body_contact_frames counts frames
# ----------------------------------------------------------------------------------------------
def test_body_contact_counts_frames_not_pairs():
    seq = []
    for _ in range(T):
        p = make_pose(nose=(0.5, 0.33, 0))
        w = np.array([0.45, 0.36, 0])                # within threshold of the nose AND the right shoulder
        p[F.POSE_R_WRIST, :3] = w
        seq.append(frame(p, right=make_hand(w, (0, -1, 0), (1, 0, 0))))
    r = feats(seq)
    assert r["body_contact_frames"] == T            # the old count gave 2 * T here
    assert r["body_contact_binary"] == 1


# ----------------------------------------------------------------------------------------------
# Correction 9: orientation features measure change, independent of the number of frames
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [10, 60])
def test_static_hand_has_zero_orientation_change(n):
    r = feats(still_sequence(n))
    for k in ("max_angle", "sum_angle", "max_rotation", "sum_rotation"):
        assert r[k] == pytest.approx(0, abs=1e-6), k


def _turning_sequence(axis_fn, total_deg, n=T):
    wrist, elbow = np.array([0.62, 0.55, 0.0]), np.array([0.66, 0.68, 0.0])
    fa = unit(wrist - elbow)
    side0 = np.array([0, 0, 1.0])
    seq = []
    for i in range(n):
        R = rot(axis_fn(fa, side0), total_deg * i / (n - 1))
        seq.append(frame(make_pose(wrist, elbow), right=make_hand(wrist, R @ fa, R @ side0)))
    return seq


def test_pure_twist_measured_as_rotation_not_flexion():
    r = feats(_turning_sequence(lambda fa, s: fa, 60))           # rotate about the forearm
    assert r["max_rotation"] == pytest.approx(60, abs=1.0)
    assert r["sum_rotation"] == pytest.approx(60, abs=1.0)
    assert r["max_angle"] == pytest.approx(0, abs=1.0)


def test_pure_flexion_measured_as_angle():
    # bend about the palm's side axis: the fingers tip toward the palm normal
    r = feats(_turning_sequence(lambda fa, s: s, 30))
    assert r["max_angle"] == pytest.approx(30, abs=1.0)
    assert r["sum_angle"] == pytest.approx(30, abs=1.0)


def test_back_and_forth_twist_travel_exceeds_max():
    wrist, elbow = np.array([0.62, 0.55, 0.0]), np.array([0.66, 0.68, 0.0])
    fa = unit(wrist - elbow)
    seq = []
    for i in range(T):
        R = rot(fa, 40 * np.sin(2 * np.pi * 2 * i / (T - 1)))      # two full back-and-forth cycles
        seq.append(frame(make_pose(wrist, elbow), right=make_hand(wrist, fa, R @ np.array([0, 0, 1.0]))))
    r = feats(seq)
    assert r["max_rotation"] == pytest.approx(40, abs=3)
    assert r["sum_rotation"] > 3 * r["max_rotation"]


# ----------------------------------------------------------------------------------------------
# Correction 10: a left-hand signer and the mirrored right-hand signer get the same orientation values
# ----------------------------------------------------------------------------------------------
def _mirror(seq):
    swap = {F.POSE_L_SHOULDER: F.POSE_R_SHOULDER, F.POSE_L_ELBOW: F.POSE_R_ELBOW,
            F.POSE_L_WRIST: F.POSE_R_WRIST, F.POSE_L_HIP: F.POSE_R_HIP}
    swap.update({v: k for k, v in swap.items()})
    out = []
    for f in seq:
        p = f["pose"].copy()
        p[:, 0] = 1 - p[:, 0]
        q = p.copy()
        for a, b in swap.items():
            q[a] = p[b]
        h = f["right_hand"].copy()
        h[:, 0] = 1 - h[:, 0]
        out.append(frame(q, left=h))
    return out


def test_left_hand_mirror_matches_right_hand():
    wrist, elbow = np.array([0.62, 0.55, 0.0]), np.array([0.66, 0.68, 0.0])
    fa = unit(wrist - elbow)
    seq = []
    for i in range(T):  # flexion and twist at the same time
        R = rot(fa, 50 * i / (T - 1)) @ rot((0, 0, 1), 25 * i / (T - 1))
        seq.append(frame(make_pose(wrist, elbow), right=make_hand(wrist, R @ fa, R @ np.array([0, 0, 1.0]))))
    r, l = feats(seq), feats(_mirror(seq))
    for k in ("max_angle", "sum_angle", "max_rotation", "sum_rotation", "aperture_range",
              "body_contact_frames", "straightness"):
        assert l[k] == pytest.approx(r[k], abs=1e-6), k
    # the palm normal points the same anatomical way for both hands
    nr, _ = F.orientation_series(F.normalize_landmarks(seq), "right_hand")
    nl, _ = F.orientation_series(F.normalize_landmarks(_mirror(seq)), "left_hand")
    mirror = np.array([-1, 1, 1])
    assert np.allclose(nl, nr * mirror, atol=1e-6)


# ----------------------------------------------------------------------------------------------
# Correction 12: hand-to-hand contact ignores the per-hand z
# ----------------------------------------------------------------------------------------------
def test_hand_contact_ignores_relative_z():
    seq = []
    for _ in range(T):
        p = make_pose()
        rh = make_hand((0.48, 0.55, 0.0), (0, -1, 0), (1, 0, 0))
        lh = make_hand((0.52, 0.55, 0.0), (0, -1, 0), (-1, 0, 0))
        lh[:, 2] += 0.5                      # large z offset (z is relative to each hand's own wrist)
        seq.append(frame(p, right=rh, left=lh))
    r = feats(seq)
    assert r["hand_contact_binary"] == 1 and r["hand_contact_frames"] == T


# ----------------------------------------------------------------------------------------------
# Correction 11: aspect ratio correction
# ----------------------------------------------------------------------------------------------
def test_aspect_correction_makes_square_units():
    # In a 2:1 video, a forearm drawn 0.1 widths right and 0.2 heights down is really at 45 degrees.
    seq = [frame(make_pose(wrist=(0.6, 0.6, 0), elbow=(0.5, 0.4, 0)), right=make_hand((0.6, 0.6, 0), (1, 1, 0), (0, 0, 1)))
           for _ in range(3)]
    _, fa = F.orientation_series(F.normalize_landmarks(seq, aspect=2.0), "right_hand")
    assert np.allclose(fa[0], unit([1, 1, 0]), atol=1e-6)
    _, fa1 = F.orientation_series(F.normalize_landmarks(seq, aspect=1.0), "right_hand")
    assert np.allclose(fa1[0], unit([1, 2, 0]), atol=1e-6)


# ----------------------------------------------------------------------------------------------
# Statistics in 12_03_2025new_svm.py (corrections 6, 7)
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stats():
    pytest.importorskip("statsmodels")
    pytest.importorskip("sklearn")
    spec = importlib.util.spec_from_file_location("svm_main", os.path.join(CODE, "12_03_2025new_svm.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_interaction_test_has_one_df_and_ignores_main_effects(stats):
    rng = np.random.default_rng(0)
    n = 300
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2.5 * x1))).astype(int)   # strong main effect, no interaction
    out = stats.test_feature_interaction(np.column_stack([x1, x2]), y, 0, 1)
    assert out["df"].iloc[0] == 1
    assert out["p"].iloc[0] > 0.01      # the old joint test gave p ~ 1e-20 here
    p_joint, _, df_joint = stats.likelihood_ratio_test(np.column_stack([x1, x2, x1 * x2]), y)
    assert df_joint == 3 and p_joint < 1e-6


def test_interaction_test_finds_a_real_interaction(stats):
    rng = np.random.default_rng(1)
    n = 400
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2.0 * x1 * x2))).astype(int)
    out = stats.test_feature_interaction(np.column_stack([x1, x2]), y, 0, 1)
    assert out["p"].iloc[0] < 1e-4


def test_lr_test_is_unpenalized_mle(stats):
    import statsmodels.api as sm
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 1))
    y = (rng.random(200) < 1 / (1 + np.exp(-x[:, 0]))).astype(int)
    p, lr, df = stats.likelihood_ratio_test(x, y)
    full = sm.Logit(y, sm.add_constant(x)).fit(disp=False)
    null = sm.Logit(y, np.ones((200, 1))).fit(disp=False)
    assert lr == pytest.approx(2 * (full.llf - null.llf), rel=1e-6)
    assert df == 1


def test_lr_df_counts_one_hot_blocks_by_rank(stats):
    rng = np.random.default_rng(3)
    k = rng.integers(0, 4, size=200)
    onehot = np.eye(4)[k]                       # 4 columns that sum to the intercept -> 3 df
    y = (rng.random(200) < 0.3 + 0.1 * k).astype(int)
    _, _, df = stats.likelihood_ratio_test(onehot, y)
    assert df == 3
