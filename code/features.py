"""
Telicity feature extraction from MediaPipe Holistic landmarks (one module, used by every analysis script).

Input: a landmarks sequence = list of frames, each a dict with keys
    'pose'       (33, 4) array  x, y, z, visibility  or None
    'left_hand'  (21, 3) array  x, y, z              or None
    'right_hand' (21, 3) array  x, y, z              or None
in MediaPipe *normalized image* coordinates: x in frame widths, y in frame heights, y grows DOWNWARD,
z = depth (smaller = closer to the camera; hand z is relative to that hand's wrist).

Output: compute_all_features(seq) -> 1-D array whose columns are named by FEATURE_NAMES.
If a sequence has too little data, every value is NaN (never zeros), so the row can be dropped.

See corrections.md (repo root) for what changed relative to 12_03_2025new_svm.py at commit 4565aaf.
"""
import numpy as np

# ---------------------------------------------------------------------------------------------
# Landmark indices. The pose model and the hand model number their points differently:
# index 0 is the NOSE in the pose model but the WRIST in the hand model.
# ---------------------------------------------------------------------------------------------
POSE_NOSE = 0
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_L_ELBOW, POSE_R_ELBOW = 13, 14
POSE_L_WRIST, POSE_R_WRIST = 15, 16
POSE_L_HIP, POSE_R_HIP = 23, 24

HAND_WRIST = 0
HAND_THUMB_TIP, HAND_INDEX_TIP, HAND_MIDDLE_TIP, HAND_RING_TIP, HAND_PINKY_TIP = 4, 8, 12, 16, 20
HAND_INDEX_MCP, HAND_PINKY_MCP = 5, 17

# Aspect-ratio correction. Normalized image coordinates use different units for x (frame width)
# and y (frame height), which distorts angles and distances in non-square video. Set ASPECT to
# video width / height (e.g. 16/9) to measure in square units. 1.0 = no correction (old behaviour).
ASPECT = 1.0

# Thresholds, in torso units (see normalize_landmarks)
ABOVE_HEAD_MARGIN = 0.1        # "above_head" = wrist higher than this above the nose
BODY_CONTACT_THRESHOLD = 0.25  # wrist within this distance of nose / shoulder / hip
HAND_CONTACT_THRESHOLD = 0.20  # any left-hand point within this (x, y) distance of any right-hand point

FOCUS_REGIONS = ["above_head", "head", "torso", "below_torso"]
DIMENSIONS = ["side", "vertical", "depth"]

PHONO_NAMES = [
    # A: orientation change (relative to the first tracked frame)
    "max_angle",            # largest |change| in flexion/extension angle (palm normal vs forearm), deg
    "sum_angle",            # total flexion/extension travel = sum of |frame-to-frame change|, deg
    "max_rotation",         # largest |pronation/supination twist| about the forearm axis, deg
    "sum_rotation",         # total twist travel = sum of |frame-to-frame change|, deg
    # B: aperture
    "aperture_change", "aperture_range", "aperture_std",
    # C: setting change (one-hot region and dimension of the largest signed within-region change)
    *[f"region_{r}" for r in FOCUS_REGIONS],
    *[f"dim_{d}" for d in DIMENSIONS],
    "best_signed_value",    # side: + = image right; vertical: + = UP; depth: + = toward camera
    # D: contact
    "body_contact_frames", "min_body_distance", "body_contact_binary",
    "hand_contact_frames", "min_hand_distance", "hand_contact_binary",
    # C (cont.)
    "straightness",
]
MOTION_NAMES = [
    "mean_velocity", "velocity_std", "max_velocity", "min_velocity",
    "mean_acceleration", "acceleration_std", "max_acceleration", "min_acceleration",
    "total_path_length",
]
FEATURE_NAMES = PHONO_NAMES + MOTION_NAMES

# Feature groups by name (indices are looked up, so they stay right if columns are added)
FEATURE_GROUP_NAMES = {
    "A_orientation": ["max_angle", "sum_angle", "max_rotation", "sum_rotation"],
    "B_aperture": ["aperture_change", "aperture_range", "aperture_std"],
    "C_setting": [f"region_{r}" for r in FOCUS_REGIONS] + [f"dim_{d}" for d in DIMENSIONS]
                 + ["best_signed_value", "straightness"],
    "D_contact": ["body_contact_frames", "min_body_distance", "body_contact_binary",
                  "hand_contact_frames", "min_hand_distance", "hand_contact_binary"],
    "M_motion": MOTION_NAMES,
}


# Short labels for plots (A1..A4, B1..B3, C1a..C4, D1..D6, M1..M9)
FEATURE_LABELS = {
    "max_angle": "A1", "sum_angle": "A2", "max_rotation": "A3", "sum_rotation": "A4",
    "aperture_change": "B1", "aperture_range": "B2", "aperture_std": "B3",
    **{f"region_{r}": f"C1{c}" for r, c in zip(FOCUS_REGIONS, "abcd")},
    **{f"dim_{d}": f"C2{c}" for d, c in zip(DIMENSIONS, "abc")},
    "best_signed_value": "C3", "straightness": "C4",
    "body_contact_frames": "D1", "min_body_distance": "D2", "body_contact_binary": "D3",
    "hand_contact_frames": "D4", "min_hand_distance": "D5", "hand_contact_binary": "D6",
    **{n: f"M{i + 1}" for i, n in enumerate(MOTION_NAMES)},
}


def idx(names):
    """Column indices of the given feature names."""
    return [FEATURE_NAMES.index(n) for n in names]


# ---------------------------------------------------------------------------------------------
# Small vector helpers
# ---------------------------------------------------------------------------------------------
def safe_unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v * 0.0


def angle_between(v1, v2):
    """Unsigned angle between two vectors, degrees (atan2 form: accurate near 0 and 180 degrees,
    where arccos of a rounded dot product is off by ~0.01-0.1 degrees)."""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(v1, v2)), np.dot(v1, v2))))


def project_onto_plane(v, normal):
    """Remove the component of v along (unit) normal."""
    return v - np.dot(v, normal) * normal


def wrap_deg(d):
    """Wrap angle differences into [-180, 180)."""
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------------------------
def torso_size(pose):
    """(shoulder width + shoulder-midpoint-to-hip-midpoint distance) / 2."""
    ls, rs = pose[POSE_L_SHOULDER, :3], pose[POSE_R_SHOULDER, :3]
    lh, rh = pose[POSE_L_HIP, :3], pose[POSE_R_HIP, :3]
    shoulder_width = np.linalg.norm(rs - ls)
    torso_height = np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2)
    return (shoulder_width + torso_height) / 2


def normalize_landmarks(landmarks_sequence, aspect=None):
    """Scale coordinates by torso size (per frame) so measures are in torso units.

    x (and z, which MediaPipe gives on the same scale as x) are first multiplied by `aspect`
    (video width / height) so that x and y are in the same units. Positions are scaled, not
    re-centred. Hands are kept only in frames where the pose is present (the scale comes from it).
    """
    aspect = ASPECT if aspect is None else aspect
    out = []
    for frame in landmarks_sequence:
        nf = {"pose": None, "left_hand": None, "right_hand": None}
        if frame["pose"] is not None:
            pose = np.array(frame["pose"], dtype=float)
            pose[:, 0] *= aspect
            pose[:, 2] *= aspect
            ts = torso_size(pose)
            scale = ts if ts > 1e-6 else 1.0
            pose[:, :3] /= scale
            nf["pose"] = pose
            for key in ("left_hand", "right_hand"):
                if frame[key] is not None:
                    h = np.array(frame[key], dtype=float)
                    h[:, 0] *= aspect
                    h[:, 2] *= aspect
                    nf[key] = h / scale
        out.append(nf)
    return out


# ---------------------------------------------------------------------------------------------
# A. Orientation
# ---------------------------------------------------------------------------------------------
def palm_normal(hand, hand_key):
    """Unit palm normal from wrist, index MCP and pinky MCP.

    The raw cross product points to opposite sides of the hand for a left and a right hand,
    so the left hand's normal is flipped: both then point the same anatomical way.
    """
    v1 = hand[HAND_INDEX_MCP] - hand[HAND_WRIST]
    v2 = hand[HAND_PINKY_MCP] - hand[HAND_WRIST]
    n = safe_unit(np.cross(v1, v2))
    return -n if hand_key == "left_hand" else n


def signed_twist(N, N0, F):
    """Signed rotation (deg) of palm normal N about forearm axis F, relative to reference N0."""
    Np = project_onto_plane(N, F)
    N0p = project_onto_plane(N0, F)
    if np.linalg.norm(Np) < 1e-6 or np.linalg.norm(N0p) < 1e-6:
        return np.nan  # palm normal along the forearm: twist undefined in this frame
    Np, N0p = safe_unit(Np), safe_unit(N0p)
    ang = angle_between(Np, N0p)
    sign = np.sign(np.dot(F, np.cross(N0p, Np)))
    return ang * (sign if sign != 0 else 1.0)


def orientation_series(landmarks_sequence, hand_key):
    """Per-frame (palm normal, forearm direction) for frames with both pose and this hand.
    Forearm = pose elbow -> pose wrist of the same side."""
    elbow = POSE_R_ELBOW if hand_key == "right_hand" else POSE_L_ELBOW
    wrist = POSE_R_WRIST if hand_key == "right_hand" else POSE_L_WRIST
    normals, forearms = [], []
    for f in landmarks_sequence:
        if f["pose"] is None or f[hand_key] is None:
            continue
        forearms.append(safe_unit(f["pose"][wrist, :3] - f["pose"][elbow, :3]))
        normals.append(palm_normal(f[hand_key], hand_key))
    return np.array(normals), np.array(forearms)


def orientation_features(palm_normals, forearm_dirs):
    """Change measures relative to the first frame; all 0 for a hand that does not turn,
    whatever the number of frames. Returns max_angle, sum_angle, max_rotation, sum_rotation."""
    if len(palm_normals) < 2:
        return (np.nan,) * 4
    flex = np.array([angle_between(N, F) for N, F in zip(palm_normals, forearm_dirs)])
    N0 = palm_normals[0]
    twist = np.array([signed_twist(N, N0, F) for N, F in zip(palm_normals, forearm_dirs)])
    twist = twist[np.isfinite(twist)]

    max_angle = float(np.max(np.abs(flex - flex[0])))
    sum_angle = float(np.sum(np.abs(np.diff(flex))))
    if len(twist) >= 2:
        max_rotation = float(np.max(np.abs(twist)))
        sum_rotation = float(np.sum(np.abs(wrap_deg(np.diff(twist)))))
    else:
        max_rotation = sum_rotation = np.nan
    return max_angle, sum_angle, max_rotation, sum_rotation


# ---------------------------------------------------------------------------------------------
# B. Aperture
# ---------------------------------------------------------------------------------------------
FINGERTIPS = [HAND_THUMB_TIP, HAND_INDEX_TIP, HAND_MIDDLE_TIP, HAND_RING_TIP, HAND_PINKY_TIP]


def aperture(hand):
    """Mean pairwise distance between the five fingertips."""
    tips = hand[FINGERTIPS]
    d = [np.linalg.norm(tips[i] - tips[j]) for i in range(5) for j in range(i + 1, 5)]
    return float(np.mean(d))


# ---------------------------------------------------------------------------------------------
# C. Setting
# ---------------------------------------------------------------------------------------------
def body_lines(pose_frames):
    """Mean nose height, shoulder-line height and hip-line height (y grows downward)."""
    nose_y = np.mean(pose_frames[:, POSE_NOSE, 1])
    shoulder_y = np.mean((pose_frames[:, POSE_L_SHOULDER, 1] + pose_frames[:, POSE_R_SHOULDER, 1]) / 2)
    hip_y = np.mean((pose_frames[:, POSE_L_HIP, 1] + pose_frames[:, POSE_R_HIP, 1]) / 2)
    return nose_y, shoulder_y, hip_y


def classify_region(wrist_y, nose_y, shoulder_y, hip_y):
    """Smaller y = higher in the image."""
    if wrist_y < nose_y - ABOVE_HEAD_MARGIN:
        return "above_head"
    if wrist_y < shoulder_y:
        return "head"
    if wrist_y < hip_y:
        return "torso"
    return "below_torso"


def signed_change(positions):
    """Signed movement along each axis for one stretch of frames (opposite movements cancel).
    Converted from image axes to body-friendly signs: vertical + = up, depth + = toward camera."""
    d = positions[-1] - positions[0] if len(positions) >= 2 else np.zeros(3)
    return {"side": float(d[0]), "vertical": float(-d[1]), "depth": float(-d[2])}


def setting_change(wrist_xyz, regions):
    """Sum signed change per region over *contiguous runs* of frames in that region only, so the
    jump between two separate visits to a region is not counted as movement. The output picks the
    region x dimension with the largest |signed change|: (region one-hot 4, dim one-hot 3, value)."""
    totals = {r: {d: 0.0 for d in DIMENSIONS} for r in FOCUS_REGIONS}
    start = 0
    for i in range(1, len(regions) + 1):
        if i == len(regions) or regions[i] != regions[start]:
            ch = signed_change(wrist_xyz[start:i])
            for d in DIMENSIONS:
                totals[regions[start]][d] += ch[d]
            start = i
    best, best_strength = None, -1.0
    for r in FOCUS_REGIONS:
        if r not in regions:
            continue
        for d in DIMENSIONS:
            if abs(totals[r][d]) > best_strength:
                best_strength, best = abs(totals[r][d]), (r, d, totals[r][d])
    region_oh = np.zeros(len(FOCUS_REGIONS))
    dim_oh = np.zeros(len(DIMENSIONS))
    value = 0.0
    if best is not None:
        region_oh[FOCUS_REGIONS.index(best[0])] = 1.0
        dim_oh[DIMENSIONS.index(best[1])] = 1.0
        value = best[2]
    return region_oh, dim_oh, value


# ---------------------------------------------------------------------------------------------
# Phonological features
# ---------------------------------------------------------------------------------------------
def dominant_hand(landmarks_sequence):
    r = sum(f["right_hand"] is not None for f in landmarks_sequence)
    l = sum(f["left_hand"] is not None for f in landmarks_sequence)
    if r == 0 and l == 0:
        return None
    return "right_hand" if r >= l else "left_hand"


def compute_phonological_features(landmarks_sequence, aspect=None, normalized=False):
    """Returns an array of len(PHONO_NAMES); all NaN if there is not enough data."""
    nan = np.full(len(PHONO_NAMES), np.nan)
    seq = landmarks_sequence if normalized else normalize_landmarks(landmarks_sequence, aspect)

    hand_key = dominant_hand(seq)
    if hand_key is None:
        return nan
    wrist_idx = POSE_R_WRIST if hand_key == "right_hand" else POSE_L_WRIST

    hand_frames = [f[hand_key] for f in seq if f[hand_key] is not None]
    pose_frames = [f["pose"] for f in seq if f["pose"] is not None]
    if len(hand_frames) < 2 or len(pose_frames) < 2:
        return nan
    hand_frames = np.array(hand_frames)
    pose_frames = np.array(pose_frames)

    # A. orientation
    normals, forearms = orientation_series(seq, hand_key)
    max_angle, sum_angle, max_rotation, sum_rotation = orientation_features(normals, forearms)

    # B. aperture
    ap = np.array([aperture(h) for h in hand_frames])
    aperture_change = abs(ap[-1] - ap[0])
    aperture_range = ap.max() - ap.min()
    aperture_std = ap.std()

    # C. setting
    nose_y, shoulder_y, hip_y = body_lines(pose_frames)
    wrist_xyz = pose_frames[:, wrist_idx, :3]
    regions = [classify_region(w[1], nose_y, shoulder_y, hip_y) for w in wrist_xyz]
    region_oh, dim_oh, best_signed_value = setting_change(wrist_xyz, regions)

    # D. contact
    body_idx = [POSE_NOSE, POSE_L_SHOULDER, POSE_R_SHOULDER, POSE_L_HIP, POSE_R_HIP]
    dists = np.linalg.norm(pose_frames[:, body_idx, :3] - wrist_xyz[:, None, :], axis=2)  # (T, 5)
    frame_min = dists.min(axis=1)
    body_contact_frames = int(np.sum(frame_min < BODY_CONTACT_THRESHOLD))  # frames, not frame x landmark
    min_body_distance = float(frame_min.min())
    body_contact_binary = int(body_contact_frames > 0)

    # Hand z is relative to each hand's own wrist, so the two hands' z are not comparable: use x, y.
    both = [(f["left_hand"], f["right_hand"]) for f in seq
            if f["left_hand"] is not None and f["right_hand"] is not None]
    hand_contact_frames = 0
    min_hand_distance = 10.0
    for lh, rh in both:
        d = np.linalg.norm(lh[:, None, :2] - rh[None, :, :2], axis=2)
        m = np.nanmin(d)
        if np.isfinite(m):
            min_hand_distance = min(min_hand_distance, float(m))
            hand_contact_frames += int(m < HAND_CONTACT_THRESHOLD)
    hand_contact_binary = int(hand_contact_frames > 0)

    # straightness of the wrist path
    path_length = np.sum(np.linalg.norm(np.diff(wrist_xyz, axis=0), axis=1))
    displacement = np.linalg.norm(wrist_xyz[-1] - wrist_xyz[0])
    straightness = displacement / (path_length + 1e-8)

    feats = np.array([
        max_angle, sum_angle, max_rotation, sum_rotation,
        aperture_change, aperture_range, aperture_std,
        *region_oh, *dim_oh, best_signed_value,
        body_contact_frames, min_body_distance, body_contact_binary,
        hand_contact_frames, min_hand_distance, hand_contact_binary,
        straightness,
    ], dtype=float)
    assert len(feats) == len(PHONO_NAMES)
    return feats


# ---------------------------------------------------------------------------------------------
# Motion features (whole-body, per frame; unchanged apart from the NaN fallback)
# ---------------------------------------------------------------------------------------------
def compute_motion_features(landmarks_sequence, aspect=None, normalized=False):
    seq = landmarks_sequence if normalized else normalize_landmarks(landmarks_sequence, aspect)
    pose_frames = [f["pose"][:, :3] for f in seq if f["pose"] is not None]
    if len(pose_frames) < 3:
        return np.full(len(MOTION_NAMES), np.nan)
    P = np.array(pose_frames)
    vel = np.diff(P, axis=0)
    acc = np.diff(vel, axis=0)
    vn = np.linalg.norm(vel.reshape(len(vel), -1), axis=1)
    an = np.linalg.norm(acc.reshape(len(acc), -1), axis=1)
    return np.array([vn.mean(), vn.std(), vn.max(), vn.min(),
                     an.mean(), an.std(), an.max(), an.min(), vn.sum()])


def compute_all_features(landmarks_sequence, aspect=None):
    """All features, in FEATURE_NAMES order."""
    seq = normalize_landmarks(landmarks_sequence, aspect)
    return np.concatenate([compute_phonological_features(seq, normalized=True),
                           compute_motion_features(seq, normalized=True)])
