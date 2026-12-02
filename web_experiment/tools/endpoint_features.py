"""
Endpoint (telicity) features for sign productions recorded by the web experiment,
and for the model videos in data/references.json.

Usage
  python tools/endpoint_features.py --refs data/references.json \
      --out analysis/endpoint_features.csv --viewer analysis/feature_check.html  path/to/pilot_results/*.json

Outputs
  <out>                    one row per sequence (model sign or participant production)
  <out>_vs_model.csv       participant value, model value and difference, per feature
  <out>_by_sign.csv        per sign x meaning condition: n and mean of each feature (within-sign comparison)
  --viewer HTML            visual check: stick figure + speed-over-time plot with the measurement
                           windows marked, for every sequence, grouped by sign (stays on this computer)

Which part of a recording is measured (the same rule for the model videos and the participants)
  The sign runs from when the first moving hand enters signing space and starts moving, until the first
  moving hand leaves signing space (hands lowered), or, if no hand leaves, until the last real movement
  ends (so time spent holding still before Stop was pressed does not count). Signing space = wrist less
  than `space_y` shoulder widths below the shoulder line. The sign is split into thirds in time:
  beginning, middle and end phase. Change measures compare the end phase with the beginning phase.
  --window whole measures participants' whole recordings instead (for comparison only).

Features (dominant hand = the hand with the longest wrist path in the sign; *_mean = mean over moving
hands). All are magnitudes, so mirrored imitation is measured the same as direct imitation.
  d_pos      distance between the mean wrist position in the beginning and in the end phase (shoulder widths)
  d_shape    mean finger-joint displacement relative to the wrist, beginning vs end phase (hand sizes)
  d_ori      angle between the mean palm normals of the beginning and end phase (degrees)
  end_decel  deceleration of the strongest stroke: (highest peak speed - speed at the flat level) / time
             between them, divided by the peak speed (1/s; larger = more abrupt stop). The flat level is
             the first frame after the peak whose speed is below flat_frac x the peak.
  decel_ms   the same stretch as a duration: highest peak -> flat level (ms; shorter = more abrupt stop)
  n_peaks    number of distinct speed peaks in the sign (expected larger for atelic signs)
  n_strokes  number of movements back and forth (repetition): 1 + the number of direction reversals, counted on
             the wrist position along its main movement axis and on the palm orientation along its main axis
             of rotation (the larger count is kept). A reversal counts only if the hand travelled at least
             stroke_frac of the range and stroke_min_pos / stroke_min_ori since the last turning point.
             A single stroke A->B = 1; A->B->A->B = 3. Rise into / drop out of signing space excluded.
  extra_strokes (in _vs_model.csv) = participant n_strokes - model n_strokes for the same sign
  dur_ms     duration of the sign (expected longer for atelic signs)
  dur_core_ms   the same without the fast rise into / drop out of signing space (the stretch not hatched in the viewer)
  dur_active_ms time inside the sign during which the hand is moving (speed >= move_frac x peak speed); pauses
                and holds do not count
  path       total wrist path length in the sign (shoulder widths)
Added Dec 2 (3D and decomposed change measures; same beginning/end phases):
  d_shape3d  handshape change measured in the hand's own 3D frame (wrist origin, axes from the palm), so turning
             the same handshape does not count as a handshape change (d_shape uses the 2D image and does)
  d_aperture change in finger spread: mean distance between the 5 fingertips, in hand sizes
  d_curl     change in finger curl: per finger, tip-to-base distance / finger length (1 = straight); mean |change|
             over the 5 fingers
  d_bend     change in wrist bend: angle between the palm normal and the forearm (elbow -> wrist), degrees
  d_twist    forearm twist (pronation/supination): rotation of the palm normal around the forearm axis, degrees
  d_side     |sideways change| of the wrist; d_vert vertical change, positive = ends higher; d_depth |change in
             depth| (toward/away from the camera; MediaPipe depth is noisy, interpret with care); shoulder widths
  region_start / region_end  major body region of the wrist (head / torso / lower) in each phase; region_change 1/0
Hand size = wrist -> middle-finger base (3D). With --world auto and data recorded with world landmarks
(mediapipe.saveWorld), handshape and orientation are computed from the metric 3D landmarks instead.
--phases stroke: the beginning phase is the stroke_frames frames just before the first speed peak's stroke starts
(speed below flat_frac x that peak), the end phase the frames just after the last peak's stroke settles. Falls back
to thirds when there is no clear stroke.
Handshape and orientation use only frames in which the hand was tracked. If the beginning or end phase has no
tracked hand, the tracked frames nearest the start / end of the sign are used instead (shape_fallback).

Coordinates: x, y converted to square units (x * width/height), centred on the shoulder midpoint and
divided by the median shoulder width of the sequence.
"""
import argparse, csv, html, json, math, os, warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN windows (hand not tracked) give NaN, by design

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
P = dict(
    smooth=5,            # median filter (frames) on wrist positions
    space_y=0.95,        # signing space: wrist less than this many shoulder widths below the shoulder line
    slow_frac=0.30,      # (model clipping) lift ends / drop starts where speed < this fraction of the peak
    move_frac=0.20,      # "moving": speed >= this fraction of the peak speed in the window
    peak_frac=0.50,      # speed peaks counted for n_peaks must exceed this fraction of the peak
    flat_frac=0.25,      # deceleration: after the highest peak, speed has reached the flat level below this fraction
    phase_frac=1/3,      # beginning / end phase = first / last third of the sign
    edge_frames=5,       # (whole-recording mode) frames used for starts_low / ends_low flags
    hand_near=0.6,       # a detected hand must be within this distance (shoulder widths) of its pose wrist
    min_vis=0.8,         # a wrist frame is "reliable" if the hand is tracked or the pose wrist visibility is at least this
    min_reliable=0.25,   # a hand with fewer reliable frames than this fraction cannot be the dominant hand
    ramp_vy=1.0,         # lift into / drop out of signing space: vertical speed above this (shoulder widths/s)
    drop_min=0.4,        # a final lowering inside signing space counts as the end of the sign if it descends this far
    two_hand_ratio=0.5,  # the other hand counts as moving if its path is at least this fraction of the dominant's
    stroke_frac=0.25,    # strokes: a direction reversal counts if the excursion is at least this fraction of the range...
    stroke_min_pos=0.08, # ...and at least this far (shoulder widths) for the wrist position
    stroke_min_ori=20.0, # ...or this many degrees for the palm orientation
    phases="thirds",     # 'thirds' (beginning / end third of the sign) or 'stroke' (just before the first stroke
                         # starts / just after the last stroke settles); set with --phases
    stroke_frames=4,     # (phases='stroke') frames in each endpoint phase (4 frames = 160 ms at 25 fps)
    region_low=0.95,     # major body regions (wrist height, shoulder widths below the shoulder line): head above the
                         # chin line (halfway between nose and shoulders), torso down to region_low (= bottom of
                         # signing space), below = lower
    min_elbow_vis=0.5,   # forearm direction needs an elbow at least this visible
    world="never",       # 'auto': use 3D world landmarks (metres) for handshape/orientation when a sequence has them;
                         # 'never': image landmarks (the model references have none until precompute is re-run)
    fallback_frames=5,   # handshape/orientation: if a phase has no tracked hand, use up to this many tracked frames
                         # nearest the start / end of the sign instead (shape_fallback = yes)
)
NEW3D = ["d_shape3d", "d_aperture", "d_curl", "d_bend", "d_twist", "d_side", "d_vert", "d_depth", "region_change"]
FEATS = ["d_pos", "d_shape", "d_ori", *NEW3D, "end_decel", "decel_ms", "n_peaks", "n_strokes", "dur_ms", "dur_core_ms", "dur_active_ms", "path"]
# Telicity index: mean of these features, each z-scored on the 12 model signs and signed so that
# higher = more telic-like (more change, more abrupt stop, fewer peaks, shorter movement).
INDEX_SIGNS = {"d_pos": 1, "d_shape": 1, "d_ori": 1, "end_decel": 1, "n_peaks": -1, "dur_ms": -1}
DRAW_POSE = [11, 12, 13, 14, 15, 16, 23, 24]  # shoulders, elbows, wrists, hips (no face points)


def medfilt(x, k):
    if k <= 1 or len(x) < k:
        return x.copy()
    h = k // 2
    pad = np.pad(x, ((h, h), (0, 0)), mode="edge")
    return np.stack([np.nanmedian(pad[i:i + k], axis=0) for i in range(len(x))])


def prepare(frames, aspect):
    """Per-frame arrays in normalized units (+ drawable points for the viewer)."""
    n = len(frames)
    t = np.array([f.get("t", i * 40) for i, f in enumerate(frames)], float)
    sw = [math.hypot((f["pose"][L_SH][0] - f["pose"][R_SH][0]) * aspect, f["pose"][L_SH][1] - f["pose"][R_SH][1])
          for f in frames if f.get("pose")]
    S = float(np.median(sw)) if sw else float("nan")
    wr = {s: np.full((n, 2), np.nan) for s in "LR"}
    shape = {s: np.full((n, 20, 2), np.nan) for s in "LR"}
    normal = {s: np.full((n, 3), np.nan) for s in "LR"}
    rel = {s: np.zeros(n, bool) for s in "LR"}
    ex = {s: dict(shape3d=np.full((n, 20, 3), np.nan), aperture=np.full(n, np.nan), ext=np.full((n, 5), np.nan),
                  normal3=np.full((n, 3), np.nan), forearm=np.full((n, 3), np.nan), z=np.full(n, np.nan)) for s in "LR"}
    nose = np.full(n, np.nan)
    world_ok = all(("pose_world" in f and f.get("pose_world")) or not f.get("pose") for f in frames) and \
        any(f.get("pose_world") for f in frames)
    use_world = P["world"] == "auto" and world_ok
    draw = []
    for i, f in enumerate(frames):
        p = f.get("pose")
        if not p:
            draw.append(None)
            continue
        cx = (p[L_SH][0] + p[R_SH][0]) / 2 * aspect
        cy = (p[L_SH][1] + p[R_SH][1]) / 2
        g = lambda q: np.array([(q[0] * aspect - cx) / S, (q[1] - cy) / S])
        d = {"p": [[round(v, 3) for v in g(p[j])] for j in DRAW_POSE]}
        nose[i] = g(p[0])[1]
        pw = f.get("pose_world") if use_world else None
        zc = ((p[L_SH][2] or 0) + (p[R_SH][2] or 0)) / 2
        for s, wi, hk in (("L", L_WR, "left_hand"), ("R", R_WR, "right_hand")):
            w = g(p[wi])
            h = f.get(hk)
            good_hand = bool(h) and np.linalg.norm(g(h[0]) - w) <= P["hand_near"]
            vis = p[wi][3] if len(p[wi]) > 3 and p[wi][3] is not None else 1.0
            wr[s][i] = w
            el = L_EL if s == "L" else R_EL
            if pw:                     # forearm (elbow -> wrist) and wrist depth in metres
                fa = np.array(pw[wi]) - np.array(pw[el])
                ex[s]["z"][i] = (pw[wi][2] - (pw[L_SH][2] + pw[R_SH][2]) / 2) / max(1e-6, math.hypot(pw[L_SH][0] - pw[R_SH][0], pw[L_SH][1] - pw[R_SH][1]))
            else:                      # image units (x, z scaled by the aspect ratio)
                fa = np.array([(p[wi][0] - p[el][0]) * aspect, p[wi][1] - p[el][1], ((p[wi][2] or 0) - (p[el][2] or 0)) * aspect])
                ex[s]["z"][i] = ((p[wi][2] or 0) - zc) * aspect / S
            ev = p[el][3] if len(p[el]) > 3 and p[el][3] is not None else 1.0
            if ev >= P["min_elbow_vis"] and np.linalg.norm(fa) > 0:
                ex[s]["forearm"][i] = fa / np.linalg.norm(fa)
            if good_hand or vis >= P["min_vis"]:
                rel[s][i] = True      # reliable frame (used only to decide which hand can be the signing hand)
            if not good_hand:
                continue  # no hand, or misassigned / spurious hand
            d[s] = [[round(v, 3) for v in g(q)] for q in h]
            H = np.array([[q[0] * aspect, q[1], (q[2] or 0) * aspect] for q in h])  # image-height units
            size = np.linalg.norm(H[9, :2] - H[0, :2])
            if size < 1e-6:
                continue
            shape[s][i] = (H[1:, :2] - H[0, :2]) / size
            nv = np.cross(H[5] - H[0], H[17] - H[0])
            nn = np.linalg.norm(nv)
            if nn > 0:
                normal[s][i] = nv / nn
            hw = f.get(hk + "_world") if use_world else None
            H3 = np.array(hw, float) if hw else H        # 3D hand: metres (world) or image units
            local = hand_local(H3)
            if local is not None:
                ex[s]["shape3d"][i], ex[s]["aperture"][i], ex[s]["ext"][i], ex[s]["normal3"][i] = local
        draw.append(d)
    for s in "LR":  # fill frames without pose by interpolation, then smooth
        x = wr[s]
        ok = ~np.isnan(x[:, 0])
        if ok.sum() >= 2:
            for k in range(2):
                x[:, k] = np.interp(np.arange(n), np.flatnonzero(ok), x[ok, k])
        wr[s] = medfilt(x, P["smooth"])
    for s in "LR":
        ex[s]["z"] = medfilt(ex[s]["z"][:, None], P["smooth"])[:, 0]
    reliable = {s: float(rel[s].mean()) if n else 0.0 for s in "LR"}
    ex["nose"], ex["world"] = nose, use_world
    return t, wr, shape, normal, draw, reliable, ex


TIPS, BASES = [4, 8, 12, 16, 20], [1, 5, 9, 13, 17]


def hand_local(H):
    """Rotation-free hand description from 21 3D points: joints in the hand's own frame (origin wrist, u = wrist ->
    middle-finger base, n = palm normal, v = n x u) in hand sizes; aperture (mean fingertip distance, hand sizes);
    per-finger extension (tip-to-base distance / finger length); palm normal."""
    size = np.linalg.norm(H[9] - H[0])
    if not np.isfinite(size) or size < 1e-6:
        return None
    u = (H[9] - H[0]) / size
    nv = np.cross(H[5] - H[0], H[17] - H[0])
    if np.linalg.norm(nv) < 1e-9:
        return None
    nv = nv / np.linalg.norm(nv)
    vv = np.cross(nv, u)
    vv = vv / (np.linalg.norm(vv) or 1)
    nv = np.cross(u, vv)
    R = np.stack([u, vv, nv])
    loc = (H[1:] - H[0]) @ R.T / size
    tips = H[TIPS]
    aperture = np.mean([np.linalg.norm(tips[a] - tips[b]) for a in range(5) for b in range(a + 1, 5)]) / size
    ext = []
    for b, tp in zip(BASES, TIPS):
        seg = sum(np.linalg.norm(H[j + 1] - H[j]) for j in range(b, tp))
        ext.append(np.linalg.norm(H[tp] - H[b]) / seg if seg > 0 else np.nan)
    return loc, aperture, np.array(ext), nv


def speed(t, x):
    v = np.zeros(len(t))
    dt = np.diff(t) / 1000.0
    dt[dt <= 0] = 1e-3
    v[1:] = np.linalg.norm(np.diff(x, axis=0), axis=1) / dt
    v[0] = v[1] if len(v) > 1 else 0
    return np.convolve(v, np.ones(3) / 3, mode="same")


def mean_dir(vs):
    vs = vs[~np.isnan(vs[:, 0])]
    if not len(vs):
        return None
    m = vs.mean(axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else None


def vertical_speed(t, x):
    vy = np.zeros(len(t))
    dt = np.diff(t) / 1000.0
    dt[dt <= 0] = 1e-3
    vy[1:] = np.diff(x[:, 1]) / dt   # positive = moving down
    vy[0] = vy[1] if len(vy) > 1 else 0
    return vy


def turning_points(sig, min_amp):
    """Indices of turning points of a 1-D signal with hysteresis: a reversal counts once the signal has moved
    back by at least min_amp from the running extreme. Returns [start, turn1, turn2, ..., end]."""
    if len(sig) < 3:
        return []
    pts, ext, d = [0], 0, 0          # d: current direction (+1 / -1 / 0 = not yet known)
    for i in range(1, len(sig)):
        if d == 0:
            if abs(sig[i] - sig[0]) >= min_amp:
                d = 1 if sig[i] > sig[0] else -1
                ext = i
        elif (sig[i] - sig[ext]) * d > 0:
            ext = i                  # still going the same way: new extreme
        elif abs(sig[i] - sig[ext]) >= min_amp:
            pts.append(ext)          # moved back far enough: the extreme was a turning point
            d, ext = -d, i
    return pts + [len(sig) - 1]


def main_axis(z):
    """Project rows of z onto their first principal component (NaN rows interpolated)."""
    z = z.copy()
    ok = ~np.isnan(z[:, 0])
    if ok.sum() < 3:
        return None
    for k in range(z.shape[1]):
        z[:, k] = np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok, k])
    zc = z - z.mean(0)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    return zc @ vt[0]


def count_strokes(x, nrm, idx):
    """n_strokes on the wrist path and the palm orientation over frames idx; returns (n, turning-point frames)."""
    best = (1, [])
    p = main_axis(x[idx])
    if p is not None:
        amp = max(P["stroke_min_pos"], P["stroke_frac"] * float(np.ptp(p)))
        tp = turning_points(medfilt(p[:, None], 3)[:, 0], amp)
        if len(tp) - 1 > best[0]:
            best = (len(tp) - 1, [int(idx[i]) for i in tp[1:-1]])
    nn = nrm[idx]
    if (~np.isnan(nn[:, 0])).sum() >= max(5, len(idx) // 3):
        q = main_axis(nn)
        if q is not None:
            # orientation in degrees along the main rotation: unit normals, so arcsin of the projection
            q = np.degrees(np.arcsin(np.clip(q, -1, 1)))
            amp = max(P["stroke_min_ori"], P["stroke_frac"] * float(np.ptp(q)))
            tq = turning_points(medfilt(q[:, None], 3)[:, 0], amp)
            if len(tq) - 1 > best[0]:
                best = (len(tq) - 1, [int(idx[i]) for i in tq[1:-1]])
    return best


def hand_window(t, x):
    """For one hand: entry into signing space, first movement, last movement, exit (or None), and the
    interior [ia, ib] = the stretch without the fast lift into / drop out of signing space."""
    y = x[:, 1]
    ins = np.flatnonzero(y < P["space_y"])
    if len(ins) < 5:
        return None
    a, b = int(ins[0]), int(ins[-1])
    v, vy = speed(t, x), vertical_speed(t, x)
    ia, ib = a, b
    if a > 0:                                   # lift: still rising fast just after entering signing space
        while ia < b and vy[ia] < -P["ramp_vy"]:
            ia += 1
    if b < len(t) - 1:                          # drop: already falling fast just before leaving it
        while ib > ia and vy[ib] > P["ramp_vy"]:
            ib -= 1
    lowered_end = None
    if b == len(t) - 1 and b - a > 10:
        # hand stays in signing space but is lowered at the end (without crossing the chest line):
        # find the lowest point in the last 0.5 s; if it is well below where the hand was during the sign,
        # walk back over the fast downward stretch before it; the sign ends where that stretch begins
        tail = [i for i in range(a, b + 1) if t[b] - t[i] <= 500]
        j = max(tail, key=lambda i: y[i])
        k = j
        while k > a and vy[k] > P["ramp_vy"]:
            k -= 1
        if k < j and y[j] - np.median(y[a:k + 1]) >= P["drop_min"] and y[j] - y[k] >= P["drop_min"]:
            ib = lowered_end = k
    if ib - ia < 3:
        ia, ib = a, b
    vpk = v[ia:ib + 1].max()
    mv = [i for i in range(a, b + 1) if v[i] >= P["move_frac"] * vpk]
    on, last = max(a, mv[0]), min(b, mv[-1])
    if lowered_end is not None:
        last = min(last, lowered_end)
    return dict(on=on, last=last, exit=b if b < len(t) - 1 else None, ia=ia, ib=ib,
                path=float(np.sum(np.linalg.norm(np.diff(x[ia:ib + 1], axis=0), axis=1))))


def sign_window(t, wr, reliable=None):
    """Sign = first moving hand enters & moves .. first moving hand exits (or the last movement ends)."""
    H = {s: w for s in "LR" if (w := hand_window(t, wr[s]))}
    if reliable:  # a mostly-untracked hand (e.g. out of view) cannot be the signing hand
        H = {s: w for s, w in H.items() if reliable[s] >= P["min_reliable"]} or H
    if not H:
        return None
    dom = max(H, key=lambda s: H[s]["path"])
    act = [s for s in H if H[s]["path"] >= P["two_hand_ratio"] * H[dom]["path"]]
    on = min(H[s]["on"] for s in act)
    last = max(H[s]["last"] for s in act)
    exits = [H[s]["exit"] for s in act if H[s]["exit"] is not None and H[s]["exit"] > on]
    off = min(min(exits), last) if exits else last
    if off - on < 4:
        on, off = min(H[s]["on"] for s in act), max(H[s]["last"] for s in act)
    return on, off, dom, act, H


def region_of(y, chin):
    return "head" if y < chin else ("torso" if y < P["region_low"] else "lower")


def hand_features(t, x, shp, nrm, w0, w1, ia=None, ib=None, ex=None, nose=None):
    """ia..ib: interior (without lift/drop ramps) used for peak speed, peaks and deceleration.
    ex: extra per-frame arrays for this hand from prepare() (3D handshape, forearm, depth)."""
    v = speed(t, x)
    win = np.arange(w0, w1 + 1)
    if len(win) < 5:
        return None, None
    i0, i1 = max(w0, ia if ia is not None else w0), min(w1, ib if ib is not None else w1)
    if i1 - i0 < 3:
        i0, i1 = w0, w1
    inner = np.arange(i0, i1 + 1)
    vpk = float(v[inner].max())
    if vpk <= 0:
        return None, None
    T0, T1 = t[w0], t[w1]
    ph = P["phase_frac"] * (T1 - T0)
    first = win[t[win] <= T0 + ph]
    last = win[t[win] >= T1 - ph]
    pk = [i for i in inner[1:-1] if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] > P["peak_frac"] * vpk]
    peaks = []
    for i in pk:  # merge peaks closer than 3 frames
        if not peaks or i - peaks[-1] >= 3:
            peaks.append(int(i))
        elif v[i] > v[peaks[-1]]:
            peaks[-1] = int(i)
    phases_used = "thirds"
    if P["phases"] == "stroke":
        fp = peaks[0] if peaks else int(inner[np.argmax(v[inner])])
        lp = peaks[-1] if peaks else fp
        on = next((i for i in range(fp - 1, w0 - 1, -1) if v[i] <= P["flat_frac"] * v[fp]), w0)
        st_ = next((i for i in range(lp + 1, w1 + 1) if v[i] <= P["flat_frac"] * v[lp]), w1)
        K = P["stroke_frames"]
        # K frames ending at the stroke onset / starting at the settle point, kept inside the sign
        f0 = max(w0, on - K + 1)
        l1 = min(w1, st_ + K - 1)
        f2 = np.arange(f0, min(w1, f0 + K - 1, max(on, f0 + K - 1)) + 1)
        l2 = np.arange(max(w0, min(st_, l1 - K + 1)), l1 + 1)
        if len(f2) >= 2 and len(l2) >= 2 and l2[0] > f2[-1]:
            first, last, phases_used = f2, l2, "stroke"
    d_pos = float(np.linalg.norm(x[last].mean(0) - x[first].mean(0)))
    tracked = [i for i in win if not np.isnan(shp[i, 0, 0])]
    half = (T0 + T1) / 2
    K = P["fallback_frames"]
    fs = [i for i in first if not np.isnan(shp[i, 0, 0])]
    ls = [i for i in last if not np.isnan(shp[i, 0, 0])]
    fallback = False
    if not fs:
        fs, fallback = [i for i in tracked if t[i] < half][:K], True
    if not ls:
        ls, fallback = [i for i in tracked if t[i] >= half][-K:], True
    d_shape = float(np.mean(np.linalg.norm(shp[ls].mean(0) - shp[fs].mean(0), axis=1))) if fs and ls else float("nan")
    fo = [i for i in first if not np.isnan(nrm[i, 0])] or [i for i in win if not np.isnan(nrm[i, 0]) and t[i] < half][:K]
    lo = [i for i in last if not np.isnan(nrm[i, 0])] or [i for i in win if not np.isnan(nrm[i, 0]) and t[i] >= half][-K:]
    na, nb = (mean_dir(nrm[fo]), mean_dir(nrm[lo])) if fo and lo else (None, None)
    d_ori = float(np.degrees(np.arccos(np.clip(na @ nb, -1, 1)))) if na is not None and nb is not None else float("nan")
    # deceleration of the strongest stroke: highest speed peak -> first frame at the flat level
    hp = int(inner[np.argmax(v[inner])])
    thr = P["flat_frac"] * v[hp]
    flat = next((i for i in range(hp + 1, i1 + 1) if v[i] <= thr), None)
    if flat is None:  # never gets that slow before the sign ends: use the slowest frame after the peak (within the sign)
        after = np.arange(hp + 1, i1 + 1)
        flat = int(after[np.argmin(v[after])]) if len(after) else hp
    onset = next((i for i in range(hp - 1, w0 - 1, -1) if v[i] <= thr), w0)
    dt_end = (t[flat] - t[hp]) / 1000.0
    end_decel = float((v[hp] - v[flat]) / dt_end / v[hp]) if dt_end > 0 and v[flat] < v[hp] else float("nan")
    decel_ms = float(t[flat] - t[hp]) if flat > hp else float("nan")
    path = float(np.sum(np.linalg.norm(np.diff(x[win], axis=0), axis=1)))
    n_strokes, turns = count_strokes(x, nrm, inner)
    dtf = np.diff(t, append=t[-1])                      # duration of each frame (ms)
    active = [i for i in win if v[i] >= P["move_frac"] * vpk]
    dur_active = float(sum(dtf[i] for i in active if i < w1))
    new = extra_change_features(t, x, first, last, win, half, ex, nose) if ex is not None else {}
    feats = dict(d_pos=d_pos, d_shape=d_shape, d_ori=d_ori, **new, phases=phases_used, end_decel=end_decel, decel_ms=decel_ms, n_peaks=len(peaks),
                 n_strokes=n_strokes, dur_ms=float(T1 - T0), dur_core_ms=float(t[i1] - t[i0]),
                 dur_active_ms=dur_active, path=path, shape_frames_start=len(fs),
                 shape_frames_end=len(ls), shape_fallback=fallback)
    dbg = dict(v=[round(float(a), 3) for a in v], y=[round(float(a), 3) for a in x[:, 1]],
               start=[int(first[0]), int(first[-1])], end=[int(last[0]), int(last[-1])],
               move=[int(w0), int(w1)], inner=[int(i0), int(i1)], peaks=peaks, stroke=[int(onset), hp, int(flat)], vpk=vpk,
               turns=turns)
    return feats, dbg


def _pick(idx, ok, win, t, half, early):
    """Frames of a phase with valid data; if none, the fallback_frames valid frames nearest that end of the sign."""
    got = [i for i in idx if ok(i)]
    if got:
        return got
    pool = [i for i in win if ok(i) and ((t[i] < half) if early else (t[i] >= half))]
    return pool[:P["fallback_frames"]] if early else pool[-P["fallback_frames"]:]


def _ang(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def extra_change_features(t, x, first, last, win, half, ex, nose):
    nan = float("nan")
    out = {}
    s3 = ex["shape3d"]
    has3 = lambda i: not np.isnan(s3[i, 0, 0])
    fs, ls = _pick(first, has3, win, t, half, True), _pick(last, has3, win, t, half, False)
    if fs and ls:
        out["d_shape3d"] = float(np.mean(np.linalg.norm(s3[ls].mean(0) - s3[fs].mean(0), axis=1)))
        out["d_aperture"] = float(abs(np.nanmean(ex["aperture"][ls]) - np.nanmean(ex["aperture"][fs])))
        out["d_curl"] = float(np.nanmean(np.abs(np.nanmean(ex["ext"][ls], 0) - np.nanmean(ex["ext"][fs], 0))))
    else:
        out.update(d_shape3d=nan, d_aperture=nan, d_curl=nan)
    N, F = ex["normal3"], ex["forearm"]
    hasNF = lambda i: not np.isnan(N[i, 0]) and not np.isnan(F[i, 0])
    fo, lo = _pick(first, hasNF, win, t, half, True), _pick(last, hasNF, win, t, half, False)
    if fo and lo:
        bend = lambda ii: float(np.mean([_ang(N[i], F[i]) for i in ii]))
        out["d_bend"] = abs(bend(lo) - bend(fo))
        Fm = mean_dir(F[fo + lo])
        proj = lambda ii: mean_dir(np.array([N[i] - (N[i] @ Fm) * Fm for i in ii]))
        a, b = proj(fo), proj(lo)
        out["d_twist"] = _ang(a, b) if a is not None and b is not None else nan
    else:
        out.update(d_bend=nan, d_twist=nan)
    dxy = x[last].mean(0) - x[first].mean(0)
    out["d_side"], out["d_vert"] = float(abs(dxy[0])), float(-dxy[1])
    z = ex["z"]
    out["d_depth"] = float(abs(np.nanmean(z[last]) - np.nanmean(z[first])))
    chin = float(np.nanmedian(nose[win])) / 2 if np.any(~np.isnan(nose[win])) else -0.35
    reg = lambda ii: max(("head", "torso", "lower"), key=lambda r: sum(region_of(x[i, 1], chin) == r for i in ii))
    out["region_start"], out["region_end"] = reg(first), reg(last)
    out["region_change"] = int(out["region_start"] != out["region_end"])
    return out


def sequence_features(frames, aspect, window="sign"):
    """window='sign' (default; model and participants) or 'whole' (the whole recording)."""
    t, wr, shape, normal, draw, reliable, ex = prepare(frames, aspect)
    n = len(t)
    sw = sign_window(t, wr, reliable)
    if sw is None:
        return None, None
    on, off, dom, act, H = sw
    if window == "whole":
        on, off = 0, n - 1
    per, dbgs = {}, {}
    for s in act:
        f, d = hand_features(t, wr[s], shape[s], normal[s], on, off, H[s]["ia"], H[s]["ib"], ex[s], ex["nose"])
        if f:
            per[s], dbgs[s] = f, d
    if dom not in per:
        return None, None
    y = wr[dom][:, 1]
    E = P["edge_frames"]
    out = {"dom_hand": dom, "two_handed": len(per) > 1, "window": window,
           "sign_start_ms": float(t[on] - t[0]), "sign_end_ms": float(t[off] - t[0]),
           "recording_ms": float(t[-1] - t[0]),
           "reliable_L": round(reliable["L"], 2), "reliable_R": round(reliable["R"], 2),
           "starts_low": bool(np.median(y[:E]) > P["space_y"]), "ends_low": bool(np.median(y[-E:]) > P["space_y"])}
    out["landmarks"] = "world" if ex["world"] else "image"
    for k in FEATS + ["shape_frames_start", "shape_frames_end", "shape_fallback", "phases", "region_start", "region_end"]:
        out[k] = per[dom][k]
    for k in FEATS:
        vals = [per[s][k] for s in per if not (isinstance(per[s][k], float) and math.isnan(per[s][k]))]
        out[k + "_mean"] = float(np.mean(vals)) if vals else float("nan")
    other = "L" if dom == "R" else "R"
    viz = {"t": [round(float(a - t[0])) for a in t], "frames": draw, "window": [int(on), int(off)],
           "dom": dom, "dbg": dbgs[dom], "other_v": [round(float(a), 3) for a in speed(t, wr[other])]}
    return out, viz


def add_index(rows, model):
    mu = {k: np.nanmean([model[i][k] for i in model]) for k in INDEX_SIGNS}
    sd = {k: np.nanstd([model[i][k] for i in model]) for k in INDEX_SIGNS}
    for r in rows:
        z = [INDEX_SIGNS[k] * (r[k] - mu[k]) / sd[k] for k in INDEX_SIGNS
             if k in r and not (isinstance(r[k], float) and math.isnan(r[k])) and sd[k] > 0]
        r["telicity_index"] = float(np.mean(z)) if z else float("nan")


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True, help="data/references.json")
    ap.add_argument("--out", required=True, help="output CSV (one row per sequence)")
    ap.add_argument("--meanings", help="sign_meanings.csv (default: next to --refs)")
    ap.add_argument("--window", choices=["sign", "whole"], default="sign",
                    help="participants: 'sign' (default, same rule as the model) or 'whole' recording (comparison only)")
    ap.add_argument("--viewer", help="write an HTML visual-check page here")
    ap.add_argument("--include-practice", action="store_true")
    ap.add_argument("--phases", choices=["thirds", "stroke"], default="thirds",
                    help="beginning/end phases for change measures: thirds of the sign (default) or around the strokes")
    ap.add_argument("--world", choices=["never", "auto"], default="never",
                    help="'auto': use 3D world landmarks for handshape/orientation when a recording has them "
                         "(re-run precompute.html first so the model references have them too)")
    ap.add_argument("files", nargs="*", help="participant data files")
    a = ap.parse_args()
    P["phases"], P["world"] = a.phases, a.world

    tel = {}
    mpath = a.meanings or os.path.join(os.path.dirname(os.path.abspath(a.refs)), "sign_meanings.csv")
    if os.path.exists(mpath):
        for r in csv.DictReader(open(mpath)):
            tel[r["sign"].strip().lower()] = r["sign_telicity"].strip()

    refs = json.load(open(a.refs))["items"]
    rows, model, vizs = [], {}, []
    for item, r in refs.items():
        f, viz = sequence_features(r["frames"], r["width"] / r["height"], window="sign")
        if f:
            row = {"source": "model", "participant": "", "item": item, "telicity": tel.get(item, ""), **f}
            model[item] = row
            rows.append(row)
            vizs.append((row, viz))
    seen = set()
    for path in sorted(a.files):
        s = json.load(open(path))
        if s.get("sessionId") in seen:
            print("skipping duplicate session", path)
            continue
        seen.add(s.get("sessionId"))
        for t in s["trials"]:
            if t.get("block") == "practice" and not a.include_practice:
                continue
            rec = t["recording"]
            f, viz = sequence_features(rec["frames"], rec["width"] / rec["height"], window=a.window)
            m = t.get("meaning") or {}
            row = {"source": "participant", "participant": s.get("participantId"), "file": os.path.basename(path),
                   "block": t.get("block", "critical"), "item": t["item"]["id"], "telicity": t["item"].get("telicity"),
                   "condition": s.get("meaningCondition"), "meaning_shown": m.get("shown"),
                   "views": t["stimulus"].get("totalPlays"), "meaning_rt_ms": m.get("rtMs"),
                   "attempts": rec.get("attempts"), **(f or {})}
            rows.append(row)
            if f:
                vizs.append((row, viz))
    add_index([r for r in rows if "d_pos" in r], model)
    write_csv(a.out, rows)
    base = a.out[:-4] if a.out.endswith(".csv") else a.out

    # participant - model
    drows = []
    for r in rows:
        if r["source"] != "participant" or r["item"] not in model or "d_pos" not in r:
            continue
        d = {k: r[k] for k in ("participant", "item", "telicity", "condition", "meaning_shown", "block", "starts_low", "ends_low")}
        d["believed_telicity"] = ({"telic": "atelic", "atelic": "telic"}.get(r["telicity"], "")
                                  if r.get("condition") == "opposite" else r["telicity"])
        for k in FEATS + ["telicity_index"]:
            d[k + "_participant"], d[k + "_model"] = r[k], model[r["item"]][k]
            d[k + "_diff"] = r[k] - model[r["item"]][k]
        d["extra_strokes"] = r["n_strokes"] - model[r["item"]]["n_strokes"]
        drows.append(d)
    if drows:
        write_csv(base + "_vs_model.csv", drows)

    # within-sign comparison: sign x condition means
    groups = {}
    for r in rows:
        if r["source"] == "participant" and "d_pos" in r:
            groups.setdefault((r["item"], r["condition"]), []).append(r)
    brows = []
    for (item, cond), rs in sorted(groups.items(), key=lambda kv: (tel.get(kv[0][0], ""), kv[0][0], kv[0][1])):
        b = {"item": item, "telicity": tel.get(item, ""), "condition": cond, "n": len(rs),
             "participants": " ".join(str(r["participant"]) for r in rs)}
        for k in FEATS + ["telicity_index"]:
            vals = [r[k] for r in rs if not (isinstance(r[k], float) and math.isnan(r[k]))]
            b[k] = float(np.mean(vals)) if vals else float("nan")
        if item in model:
            b["extra_strokes"] = b["n_strokes"] - model[item]["n_strokes"]
        brows.append(b)
    if brows:
        write_csv(base + "_by_sign.csv", brows)

    if a.viewer:
        write_viewer(a.viewer, vizs, brows, tel)
    print(f"wrote {a.out} ({len(rows)} rows), {base}_vs_model.csv ({len(drows)}), {base}_by_sign.csv ({len(brows)})"
          + (f", {a.viewer}" if a.viewer else ""))


# ---------------------------------------------------------------------------------------------
def write_viewer(path, vizs, brows, tel):
    seqs = []
    for row, viz in vizs:
        feats = {k: (None if isinstance(row.get(k), float) and math.isnan(row[k]) else row.get(k))
                 for k in FEATS + ["telicity_index", "dom_hand", "two_handed", "starts_low", "ends_low", "window", "shape_fallback"]}
        seqs.append({"source": row["source"], "pid": row.get("participant") or "", "item": row["item"],
                     "telicity": row.get("telicity") or tel.get(row["item"], ""), "condition": row.get("condition") or "",
                     "shown": row.get("meaning_shown") or "", "views": row.get("views"), "mrt": row.get("meaning_rt_ms"),
                     "attempts": row.get("attempts"), "feats": feats, **viz})
    data = json.dumps({"seqs": seqs, "bysign": brows, "feats": FEATS}, separators=(",", ":"),
                      default=lambda o: None if isinstance(o, float) and math.isnan(o) else o).replace("NaN", "null")
    with open(path, "w") as fh:
        fh.write(VIEWER.replace("/*DATA*/", data.replace("</", "<\\/")))


VIEWER = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Endpoint Feature Check</title>
<style>
:root{--bg:#fff;--fg:#111;--muted:#666;--line:#ddd;--card:#fafafa;--dom:#d9480f;--oth:#999;--start:rgba(34,139,34,.18);--end:rgba(220,38,38,.18);--move:rgba(37,99,235,.07);--sk:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#eee;--muted:#9a9a9a;--line:#333;--card:#1c1c1c;--sk:#60a5fa}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:1.3rem;margin:.2em 0}h2{font-size:1.1rem;margin:1.4em 0 .4em}
.muted{color:var(--muted)}.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:10px 0}
select,button{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.card{display:grid;grid-template-columns:200px 1fr;gap:12px;border:1px solid var(--line);border-radius:8px;padding:10px;margin:8px 0;background:var(--card)}
.card.model{border-color:var(--sk)}.head{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:10px;align-items:baseline}
.head b{font-size:1rem}.tag{font-size:.8rem;padding:1px 6px;border-radius:10px;border:1px solid var(--line)}.warn{border-color:#d97706;color:#d97706}
canvas.sk{width:200px;height:200px;background:var(--bg);border:1px solid var(--line);border-radius:6px}
svg{width:100%;display:block;cursor:crosshair}svg.sp{height:170px}svg.ht{height:120px;margin-top:4px}
table{border-collapse:collapse;font-size:.85rem;margin-top:4px;display:block;max-width:100%;overflow-x:auto}td,th{padding:2px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.legend span{display:inline-block;margin-right:12px}.sw{display:inline-block;width:12px;height:10px;vertical-align:-1px;margin-right:4px;border-radius:2px}
@media (max-width:700px){.card{grid-template-columns:1fr}canvas.sk{margin:0 auto}}
</style></head><body><main>
<h1>Endpoint feature check</h1>
<p class="muted">Each card shows one recording. Left: the stick figure (scaled so everyone's shoulders are the same size; blue = body, orange = the hand that moves most, grey = the other hand).
Right, top: <b>hand speed</b> over time — how fast the orange hand's wrist moves (in shoulder widths per second); every bump is a movement, flat near 0 = holding still.
Right, bottom: <b>hand height</b> over time — the dashed line is the bottom of signing space, so the line dropping below it means the hands were lowered (e.g. resting in the lap).
Press <b>Play</b>, or click anywhere on either plot to jump to that moment; the black vertical line marks the frame shown in the stick figure.</p>
<p class="legend muted"><span><i class="sw" style="background:var(--dom)"></i>dominant-hand speed</span><span><i class="sw" style="background:var(--oth)"></i>other hand</span>
<span><i class="sw" style="background:var(--start)"></i>beginning phase</span><span><i class="sw" style="background:var(--move)"></i>middle phase</span><span><i class="sw" style="background:var(--end)"></i>end phase</span>
<span>(the three together = the detected sign; dur_ms)</span><span>hatched = rise into / drop out of signing space (not used for peaks or deceleration)</span><span>● speed peaks (n_peaks) · dashed = 50% of peak speed</span><span><b style="color:#0d9488">▼</b> direction reversals (n_strokes = reversals + 1)</span>
<span><i class="sw" style="background:rgba(147,51,234,.45)"></i>deceleration (telic signs only): ◆ highest peak → flat level (speed below 25% of that peak); purple dotted line = start of that stroke</span></p>
<div class="bar"><label>Sign <select id="sign"></select></label><label>Speed <select id="spd"><option>0.25</option><option>0.5</option><option selected>1</option></select></label>
<button id="playall">Play all cards</button></div>
<div id="bysign"></div><div id="cards"></div>
</main>
<script>
const D = /*DATA*/;
const POSE_EDGES=[[0,1],[0,2],[2,4],[1,3],[3,5],[0,6],[1,7],[6,7]]; // indices into DRAW_POSE
const HAND_EDGES=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=(v,k)=>v==null?'–':typeof v==='boolean'?(v?'yes':'no'):(k==='n_peaks'||k==='n_strokes')?(Number.isInteger(v)?v:Number(v).toFixed(2)):(k.startsWith('dur')||k==='decel_ms')?Math.round(v):Number(v).toFixed(2);
const items=[...new Set(D.seqs.map(s=>s.item))].sort((a,b)=>{const ta=D.seqs.find(s=>s.item===a).telicity,tb=D.seqs.find(s=>s.item===b).telicity;return ta===tb?a.localeCompare(b):ta.localeCompare(tb)});
const sel=document.getElementById('sign');
items.forEach(i=>{const s=D.seqs.find(x=>x.item===i);const n=D.seqs.filter(x=>x.item===i&&x.source==='participant').length;sel.add(new Option(`${i} (${s.telicity}) · ${n} production${n===1?'':'s'}`,i))});
let players=[];
function render(item){
  players.forEach(p=>p.stop());players=[];
  const rows=D.bysign.filter(b=>b.item===item);
  document.getElementById('bysign').innerHTML=rows.length?`<h2>${item}: mean per meaning condition</h2><table><tr><th>condition</th><th>n</th><th>participants</th>${D.feats.map(k=>`<th>${k}</th>`).join('')}<th>telicity_index</th></tr>`+
    [...D.seqs.filter(s=>s.item===item&&s.source==='model').map(s=>`<tr><td><b>model</b></td><td></td><td></td>${D.feats.map(k=>`<td>${fmt(s.feats[k],k)}</td>`).join('')}<td>${fmt(s.feats.telicity_index)}</td></tr>`),
     ...rows.map(b=>`<tr><td>${b.condition}</td><td>${b.n}</td><td>${b.participants}</td>${D.feats.map(k=>`<td>${fmt(b[k],k)}</td>`).join('')}<td>${fmt(b.telicity_index)}</td></tr>`)].join('')+'</table>':'';
  const box=document.getElementById('cards');box.innerHTML='';
  const order={correct:0,same:1,opposite:2};
  D.seqs.filter(s=>s.item===item).sort((a,b)=>(a.source==='model'?-1:b.source==='model'?1:(order[a.condition]-order[b.condition])||String(a.pid).localeCompare(String(b.pid)))).forEach(s=>players.push(card(box,s)));
}
function card(box,s){
  const el=document.createElement('div');el.className='card'+(s.source==='model'?' model':'');
  const f=s.feats,warn=[f.starts_low?'starts low':'',f.ends_low?'ends low (hands lowered?)':'',f.shape_fallback?'handshape from nearest tracked frames':''].filter(Boolean);
  el.innerHTML=`<div class="head"><b>${s.source==='model'?'Model':'Participant '+s.pid}</b>
    ${f.window==='whole'?'<span class="tag warn">whole recording</span>':''}${s.source==='model'?'':`<span class="tag">${s.condition}</span><span class="muted">told: “${s.shown}” · read ${(s.mrt/1000).toFixed(1)} s · watched ${s.views}× · ${s.attempts} attempt${s.attempts>1?'s':''}</span>`}
    <span class="muted">dominant hand ${f.dom_hand}${f.two_handed?' · two-handed':''}</span>${warn.map(w=>`<span class="tag warn">${w}</span>`).join('')}
    <button class="pp">Play</button><span class="muted tm"></span></div>
    <canvas class="sk" width="400" height="400"></canvas>
    <div><svg class="sp"></svg><svg class="ht"></svg><table><tr>${D.feats.map(k=>`<th>${k}</th>`).join('')}<th>index</th></tr><tr>${D.feats.map(k=>`<td>${s.telicity!=='telic'&&(k==='end_decel'||k==='decel_ms')?'n/a':fmt(f[k],k)}</td>`).join('')}<td>${fmt(f.telicity_index)}</td></tr></table></div>`;
  box.appendChild(el);
  const cv=el.querySelector('canvas'),ctx=cv.getContext('2d'),svg=el.querySelector('svg.sp'),svg2=el.querySelector('svg.ht'),tm=el.querySelector('.tm'),pp=el.querySelector('.pp');
  const n=s.t.length,T=s.t[n-1]||1,v=s.dbg.v,ov=s.other_v||[],vmax=Math.max(...v,...ov,1e-6);
  const W=1000,H=170,padL=60,padR=12,padT=22,padB=24,X=i=>padL+(W-padL-padR)*s.t[i]/T,Y=a=>H-padB-(H-padT-padB)*a/vmax;
  const band=(r,c,h=H)=>r?`<rect x="${X(r[0])}" y="${padT}" width="${Math.max(2,X(r[1])-X(r[0]))}" height="${h-padT-padB}" fill="${c}"/>`:'';
  const line=(a,c,w,Yf=Y)=>`<polyline fill="none" stroke="${c}" stroke-width="${w}" points="${a.map((y,i)=>X(i).toFixed(1)+','+Yf(y).toFixed(1)).join(' ')}"/>`;
  const txt=(x,y,t,o='')=>`<text x="${x}" y="${y}" font-size="12" fill="${css('--muted')}" ${o}>${t}</text>`;
  const ticks=(vals,Yf,f)=>vals.map(t=>`<line x1="${padL-4}" x2="${padL}" y1="${Yf(t)}" y2="${Yf(t)}" stroke="${css('--muted')}"/>${txt(padL-7,Yf(t)+4,f(t),'text-anchor="end"')}`).join('');
  const xticks=(Hh)=>{let o='';for(let k=0;k<=T/1000;k+=0.5){const x=padL+(W-padL-padR)*k*1000/T;o+=`<line x1="${x}" x2="${x}" y1="${Hh-padB}" y2="${Hh-padB+4}" stroke="${css('--muted')}"/>${txt(x,Hh-6,k.toFixed(1)+'s','text-anchor="middle"')}`}return o};
  const axes=(Hh)=>`<line x1="${padL}" x2="${padL}" y1="${padT}" y2="${Hh-padB}" stroke="${css('--muted')}"/><line x1="${padL}" x2="${W-padR}" y1="${Hh-padB}" y2="${Hh-padB}" stroke="${css('--muted')}"/>`;
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.setAttribute('preserveAspectRatio','none');
  const ramps=[s.dbg.inner[0]>s.dbg.move[0]?[s.dbg.move[0],s.dbg.inner[0]]:null, s.dbg.inner[1]<s.dbg.move[1]?[s.dbg.inner[1],s.dbg.move[1]]:null];
  svg.innerHTML=band(s.dbg.move,css('--move'))+ramps.map(r=>r?`<rect x="${X(r[0])}" y="${padT}" width="${Math.max(2,X(r[1])-X(r[0]))}" height="${H-padT-padB}" fill="url(#hatch)"/>`:'').join('')+
    `<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="${css('--muted')}" stroke-width="2" opacity=".35"/></pattern></defs>`+band(s.dbg.start,css('--start'))+band(s.dbg.end,css('--end'))+axes(H)+
    ticks([0,vmax/2,vmax],Y,t=>t.toFixed(1))+xticks(H)+
    `<line x1="${padL}" x2="${W-padR}" y1="${Y(.5*s.dbg.vpk)}" y2="${Y(.5*s.dbg.vpk)}" stroke="${css('--muted')}" stroke-dasharray="4 4" stroke-width="1"/>`+
    (ov.length?line(ov,css('--oth'),1.5):'')+line(v,css('--dom'),2.5)+
    s.dbg.peaks.map(i=>`<circle cx="${X(i)}" cy="${Y(v[i])}" r="5" fill="${css('--dom')}"/>`).join('')+
    (s.dbg.turns||[]).map(i=>`<path d="M${X(i)-6},${padT+2}L${X(i)+6},${padT+2}L${X(i)},${padT+12}Z" fill="#0d9488"/>`).join('')+
    (s.telicity!=='telic'?'':(()=>{const [o,p,f]=s.dbg.stroke;return `<rect x="${X(p)}" y="${padT}" width="${Math.max(2,X(f)-X(p))}" height="${H-padT-padB}" fill="rgba(147,51,234,.28)"/>`+
      `<line x1="${X(o)}" x2="${X(o)}" y1="${padT}" y2="${H-padB}" stroke="rgb(147,51,234)" stroke-dasharray="3 3"/>`+
      `<path d="M${X(p)} ${Y(v[p])-9} l7 9 l-7 9 l-7 -9z" fill="none" stroke="${css('--fg')}" stroke-width="1.5"/>`+
      txt(X(f)+4,padT+12,`decel ${Math.round(s.t[f]-s.t[p])} ms`)})())+
    txt(padL+6,14,'HAND SPEED — how fast the wrist moves (shoulder widths per second). High = moving, near 0 = still.')+
    `<line class="cur" x1="${padL}" x2="${padL}" y1="${padT-4}" y2="${H-padB+4}" stroke="${css('--fg')}" stroke-width="1.5"/>`;
  // height panel: wrist height relative to the shoulders (up = higher); dashed = bottom of signing space
  const H2=120,yv=s.dbg.y,ylo=Math.max(1.8,...yv),yhi=Math.min(-0.6,...yv),Y2=y=>padT+(H2-padT-padB)*(y-yhi)/(ylo-yhi);
  svg2.setAttribute('viewBox',`0 0 ${W} ${H2}`);svg2.setAttribute('preserveAspectRatio','none');
  svg2.innerHTML=band(s.dbg.start,css('--start'),H2)+band(s.dbg.end,css('--end'),H2)+axes(H2)+
    ticks([0,0.95,1.6].filter(t=>t<=ylo&&t>=yhi),Y2,t=>t===0?'shoulders':t===0.95?'chest':'lap')+xticks(H2)+
    `<line x1="${padL}" x2="${W-padR}" y1="${Y2(0.95)}" y2="${Y2(0.95)}" stroke="${css('--muted')}" stroke-dasharray="4 4"/>`+
    line(yv,css('--dom'),2,Y2)+txt(padL+6,14,'HAND HEIGHT — wrist height of the dominant hand; below the dashed line = out of signing space (lowered).')+
    `<line class="cur" x1="${padL}" x2="${padL}" y1="${padT-4}" y2="${H2-padB+4}" stroke="${css('--fg')}" stroke-width="1.5"/>`;
  const cur=svg.querySelector('.cur'),cur2=svg2.querySelector('.cur');let i=0,pos=0,playing=false,last=0,raf=0;
  function draw(){
    const fr=s.frames[i];ctx.clearRect(0,0,400,400);
    const M=p=>[200+p[0]*85,120+p[1]*85];
    if(fr){ctx.lineCap='round';
      const stroke=(a,b,c,w)=>{const p=M(a),q=M(b);ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke()};
      POSE_EDGES.forEach(([a,b])=>stroke(fr.p[a],fr.p[b],css('--sk'),4));
      for(const h of ['L','R'])if(fr[h]){const c=h===s.dom?css('--dom'):css('--oth');HAND_EDGES.forEach(([a,b])=>stroke(fr[h][a],fr[h][b],c,2))}
    }
    const inS=i>=s.dbg.start[0]&&i<=s.dbg.start[1],inE=i>=s.dbg.end[0]&&i<=s.dbg.end[1],inW=i>=s.window[0]&&i<=s.window[1];
    ctx.fillStyle=inS?'#228b22':inE?'#dc2626':css('--muted');ctx.font='22px sans-serif';ctx.fillText(inS?'beginning phase':inE?'end phase':inW?'middle phase':'outside the sign',12,388);
    for(const c of [cur,cur2]){c.setAttribute('x1',X(i));c.setAttribute('x2',X(i))}tm.textContent=(s.t[i]/1000).toFixed(2)+' s';
  }
  function tick(now){if(!playing)return;const sp=+document.getElementById('spd').value;
    pos+=Math.max(0,now-last)*sp;last=Math.max(last,now);           // running playback clock (ms)
    while(i<n-1&&s.t[i+1]<=pos)i++;
    if(pos>=s.t[n-1]){i=n-1;draw();playing=false;pp.textContent='Play';return}
    draw();raf=requestAnimationFrame(tick)}
  const play=()=>{if(i>=n-1){i=0}pos=s.t[i];playing=true;pp.textContent='Pause';last=performance.now();raf=requestAnimationFrame(tick)};
  const stop=()=>{playing=false;pp.textContent='Play';cancelAnimationFrame(raf)};
  pp.onclick=()=>playing?stop():play();
  const seek=(e,el)=>{const r=el.getBoundingClientRect();const tt=((e.clientX-r.left)/r.width*W-padL)/(W-padL-padR)*T;i=0;while(i<n-1&&s.t[i+1]<=tt)i++;pos=s.t[i];draw()};
  svg.onclick=e=>seek(e,svg);svg2.onclick=e=>seek(e,svg2);
  draw();return{play,stop};
}
sel.onchange=()=>render(sel.value);
document.getElementById('playall').onclick=()=>players.forEach(p=>p.play());
render(items[0]);
</script></body></html>"""


if __name__ == "__main__":
    main()
