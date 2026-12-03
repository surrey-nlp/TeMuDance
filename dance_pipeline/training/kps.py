"""Training validation predicates on raw SMPL body joints sampled at 30 fps."""
import numpy as np

EDGE_FPS = 30
PELVIS = 0
L_HIP, R_HIP = 1, 2
L_ANKLE, R_ANKLE = 7, 8
HEAD = 15
L_SHOULDER, R_SHOULDER = 16, 17
L_WRIST, R_WRIST = 20, 21


# Function source: eval_closedset_kcs.py; SHA256 0e35372e8d7ee5993f778c73a0697944cbe049a6f77868aa13c33933228088eb


def _guess_height_axis(joints):
    """
    Auto-detect height axis by head-pelvis separation.
    """
    pelvis_mean = joints[:, PELVIS, :].mean(axis=0)
    head_mean = joints[:, HEAD, :].mean(axis=0)
    diff = head_mean - pelvis_mean
    candidates = np.where(diff > 0)[0]
    if len(candidates) == 0:
        candidates = np.array([0, 1, 2])
    best = candidates[np.argmax(np.abs(diff[candidates]))]
    return int(best)


def _ground_axes(joints):
    h = _guess_height_axis(joints)
    g = [i for i in range(3) if i != h]
    return (h, g)


def _shoulder_width_ground(joints):
    """
    Robust scale proxy: average shoulder distance on the ground plane.
    """
    _, g = _ground_axes(joints)
    ls = joints[:, L_SHOULDER, :][:, g]
    rs = joints[:, R_SHOULDER, :][:, g]
    d = np.linalg.norm(rs - ls, axis=1)
    return float(np.clip(d.mean(), 1e-06, 1000000.0))


def _count_sign_crossings(sig, eps=0.0001):
    """Count sign changes while ignoring near-zero noise."""
    sig = np.asarray(sig, dtype=np.float32)
    sgn = np.sign(sig)
    sgn[np.abs(sig) < eps] = 0
    for i in range(1, len(sgn)):
        if sgn[i] == 0:
            sgn[i] = sgn[i - 1]
    return int(np.sum(sgn[1:] * sgn[:-1] < 0))


def _detect_walk_move(joints, min_displacement_abs=0.25, min_disp_sw_ratio=1.0, min_step_crossings=2):
    """
    Walk/move with stricter semantics:
      1) sufficient ground displacement (absolute + body-scale relative),
      2) left/right step alternation evidence.
    This avoids counting generic null drift as "walk".
    """
    _, g = _ground_axes(joints)
    pelvis = joints[:, PELVIS, :][:, g]
    net_vec = pelvis[-1] - pelvis[0]
    net_disp = float(np.linalg.norm(net_vec))
    sw = _shoulder_width_ground(joints)
    disp_thr = max(float(min_displacement_abs), float(min_disp_sw_ratio) * sw)
    if net_disp <= disp_thr:
        return False
    if net_disp > 1e-06:
        axis = net_vec / net_disp
    else:
        axis = np.array([1.0, 0.0], dtype=np.float32)
    la = joints[:, L_ANKLE, :][:, g]
    ra = joints[:, R_ANKLE, :][:, g]
    lr_along_move = (la - ra) @ axis
    crossings = _count_sign_crossings(lr_along_move, eps=0.02 * sw)
    return bool(crossings >= int(min_step_crossings))


def _detect_hands_up(joints, min_ratio=0.08):
    h, _ = _ground_axes(joints)
    l_above = joints[:, L_WRIST, h] > joints[:, L_SHOULDER, h]
    r_above = joints[:, R_WRIST, h] > joints[:, R_SHOULDER, h]
    both = l_above & r_above
    either = l_above | r_above
    return bool(both.mean() >= min_ratio or either.mean() >= min_ratio * 2)


def _detect_kick(joints, min_abs_lift=0.3, dominance_gap=0.08):
    """
    Kick: ankle height increases noticeably from its early-rest height.
    Use stricter lift + single-leg dominance to reduce null false positives.
    """
    h, _ = _ground_axes(joints)
    rest_l = joints[:10, L_ANKLE, h].mean()
    rest_r = joints[:10, R_ANKLE, h].mean()
    peak_l = joints[:, L_ANKLE, h].max()
    peak_r = joints[:, R_ANKLE, h].max()
    lift_l = float(peak_l - rest_l)
    lift_r = float(peak_r - rest_r)
    high = max(lift_l, lift_r)
    low = min(lift_l, lift_r)
    return bool(high > min_abs_lift and high - low > dominance_gap)


def _detect_clap(joints, ratio=0.6, min_ratio_frames=0.1):
    """
    Clap/hands together: wrists get close (relative to shoulder width).
    Raised from 0.55/0.05 to 0.60/0.10 to reduce false-positives in dance
    (dance often has hands passing near each other briefly).
    """
    _, g = _ground_axes(joints)
    sw = _shoulder_width_ground(joints)
    lw = joints[:, L_WRIST, :][:, g]
    rw = joints[:, R_WRIST, :][:, g]
    dist = np.linalg.norm(rw - lw, axis=1)
    return bool((dist < ratio * sw).mean() >= min_ratio_frames)


def _detect_wave_hand(joints, amp_ratio=0.4, min_zero_cross=3, fmin=0.5, fmax=2.5):
    """
    Wave: right wrist oscillates laterally relative to right shoulder.
    - Choose dominant ground axis of motion automatically.
    - Require amplitude and at least a few direction changes.
    """
    _, g = _ground_axes(joints)
    sw = _shoulder_width_ground(joints)
    w = joints[:, R_WRIST, :][:, g]
    s = joints[:, R_SHOULDER, :][:, g]
    rel = w - s
    rng0 = float(rel[:, 0].max() - rel[:, 0].min())
    rng1 = float(rel[:, 1].max() - rel[:, 1].min())
    axis = 0 if rng0 >= rng1 else 1
    sig = rel[:, axis].astype(np.float32)
    sig = sig - sig.mean()
    amp = float(sig.max() - sig.min())
    vel = np.diff(sig)
    if len(vel) < 3:
        return False
    sgn = np.sign(vel)
    for i in range(1, len(sgn)):
        if sgn[i] == 0:
            sgn[i] = sgn[i - 1]
    zc = int(np.sum(sgn[1:] * sgn[:-1] < 0))
    n = sig.shape[0]
    if n < 16:
        return False
    win = np.hanning(n).astype(np.float32)
    spec = np.fft.rfft(sig * win)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / EDGE_FPS)
    if mag.shape[0] > 0:
        mag[0] = 0.0
    k = int(np.argmax(mag)) if mag.shape[0] > 0 else 0
    fpk = float(freqs[k]) if k < freqs.shape[0] else 0.0
    return bool(amp > amp_ratio * sw and zc >= min_zero_cross and (fmin <= fpk <= fmax))


# Function source: eval_closedset_kcs3.py; SHA256 c88913df95bf4b83272223f153e29145081e3f1d54d67cb66677a4816b25f0ec


def _wrap_pi(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def det_turn(joints, min_cum_deg=90.0):
    """Turn: cumulative hip-line rotation ≥ 90°."""
    _, g = _ground_axes(joints)
    hip_vec = joints[:, R_HIP, :][:, g] - joints[:, L_HIP, :][:, g]
    yaw = np.arctan2(hip_vec[:, 1], hip_vec[:, 0])
    dyaw = _wrap_pi(np.diff(yaw))
    cum_deg = float(np.degrees(np.sum(np.abs(dyaw))) if dyaw.size else 0.0)
    return bool(cum_deg > min_cum_deg)


def det_jump(joints, min_lift=0.12, vel_thresh=0.6):
    """Raised threshold from 0.05 to 0.12 to reduce false-positives on dance bounces."""
    h, _ = _ground_axes(joints)
    pelvis_h = joints[:, PELVIS, h]
    rest = float(pelvis_h[:10].mean())
    peak = float(pelvis_h.max())
    lift = peak - rest
    vel = np.diff(pelvis_h) * EDGE_FPS
    peak_vel = float(vel.max()) if len(vel) else 0.0
    return bool(lift > min_lift and peak_vel > vel_thresh)


def det_crouch(joints, drop_ratio=0.15):
    h, _ = _ground_axes(joints)
    pelvis_h = joints[:, PELVIS, h]
    rest = float(pelvis_h[:10].mean())
    mn = float(pelvis_h.min())
    drop = rest - mn
    thr = max(0.08, drop_ratio * max(abs(rest), 1e-06))
    return bool(drop > thr)


def _detect_clap_3d(joints):
    sigma_s = _shoulder_width_ground(joints)
    distance = np.linalg.norm(joints[:, L_WRIST] - joints[:, R_WRIST], axis=1)
    return bool((distance < 0.60 * sigma_s).mean() >= 0.10)


PREDICATES = {
    "crouch": det_crouch,
    "hands_up": _detect_hands_up,
    "kick": _detect_kick,
    "clap": _detect_clap,
    "walk_move": _detect_walk_move,
    "jump": det_jump,
    "turn": det_turn,
    "wave": _detect_wave_hand,
}


def evaluate_primitive(joints, primitive, *, clap_distance="ground_plane"):
    """Return one boolean success decision for a raw 30-fps joint sequence."""
    joints = np.asarray(joints)
    if joints.ndim != 3 or joints.shape[0] < 10 or joints.shape[1] < 22 or joints.shape[2] != 3:
        raise ValueError("Expected joints shaped [T >= 10, J >= 22, 3]")
    if not np.isfinite(joints).all():
        raise ValueError("Joints must be finite")
    if clap_distance not in {"ground_plane", "3d"}:
        raise ValueError("clap_distance must be ground_plane or 3d")
    if primitive == "clap" and clap_distance == "3d":
        return _detect_clap_3d(joints)
    return bool(PREDICATES[primitive](joints))
