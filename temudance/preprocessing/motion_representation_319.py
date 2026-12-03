"""Extract 319-dim motion features (FineDance layout) from the 52-joint HumanML3D data.

Input : HumanML3D_52/joints/{name}.npy, the dict {'full_pose', 'poses', 'trans'} written by the
        52-joint raw_pose_processing.py (SMPL-H, nominal 20 fps). That script stores
          poses     = AMASS axis-angle with the y/z components negated (reflect_pose_params),
          trans     = AMASS trans mapped (x, y, z) -> (-x, z, y),
          full_pose = AMASS joints with x negated;
        load_amass_params() undoes exactly these steps. Run --check first: pelvis_offset_std
        should be ~1e-6, otherwise the input was produced differently.
Output: {out_dir}/{name}.npy and {out_dir}/M{name}.npy, float32 (T, 319)
        = [foot contacts (4) | root translation (3) | 52 x rot6d (312)],
        the same layout as FineDance pre_motion.py.

Conventions:
  * joint order 0-21 body, 22-36 left hand, 37-51 right hand (SMPL-H == SMPL-X without jaw/eyes);
  * local joint rotations are the original AMASS ones, hand pose is absolute (flat_hand_mean=True);
  * world frame is y-up, AMASS (x, y, z) -> (y, z, x), no per-clip facing alignment;
  * root translation is SMPL-X `transl`, shifted so the first frame is (0, 0, 0);
  * contacts: SMPL-X joints 7, 8, 10, 11, per-frame speed < 0.01 m at 30 fps (scaled for other fps);
  * M{name} is the left/right mirror, rebuilt here (the M*.npy from raw_pose_processing.py are ignored).

Requires torch, pytorch3d, smplx, tqdm and SMPLX_NEUTRAL.npz. CPU is enough.
    python motion_representation_319.py --check 20                          # self-test, writes nothing
    python motion_representation_319.py --num 10 --out_dir ./motion319_test  # quick test
    python motion_representation_319.py                                     # full run, 30 fps
"""
import argparse
import os
from os.path import join as pjoin

import numpy as np
import torch
from pytorch3d.transforms import (axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_quaternion,
                                  matrix_to_rotation_6d, quaternion_to_matrix,
                                  rotation_6d_to_matrix)
from smplx.lbs import batch_rigid_transform
from tqdm import tqdm

SRC_FPS = 20
JOINTS_NUM = 52
FOOT_IDX = [7, 8, 10, 11]

# raw_pose_processing.py stored trans as M @ trans_amass, i.e. (x, y, z) -> (-x, z, y).
# M is symmetric and orthogonal, so it is also its own inverse.
M_HML = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], dtype=np.float32)
# AMASS z-up -> model y-up, (x, y, z) -> (y, z, x).
G_WORLD = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]], dtype=np.float32)

BODY_PAIRS = [(1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21)]
HAND_PAIRS = [(22 + k, 37 + k) for k in range(15)]


def mirror_index():
    perm = np.arange(JOINTS_NUM)
    for l, r in BODY_PAIRS + HAND_PAIRS:
        perm[l], perm[r] = r, l
    return torch.from_numpy(perm)


MIRROR_PERM = mirror_index()


class SMPLXJoints:
    """Joint-only SMPL-X forward kinematics (neutral, betas = 0), same joints as smplx.SMPLX."""

    def __init__(self, model_path, device):
        z = np.load(model_path, allow_pickle=True)
        J = z['J_regressor'] @ z['v_template']                       # (55, 3)
        parents = z['kintree_table'][0].astype(np.int64)
        parents[0] = -1
        self.J = torch.tensor(J, dtype=torch.float32, device=device)
        self.parents = torch.tensor(parents, device=device)

    def __call__(self, R52, transl):
        # SMPL-H 52 -> SMPL-X 55: identity for jaw / left eye / right eye (22-24)
        T = R52.shape[0]
        eye = torch.eye(3, device=R52.device).expand(T, 3, 3, 3)
        R55 = torch.cat([R52[:, :22], eye, R52[:, 22:]], dim=1)
        joints, _ = batch_rigid_transform(R55, self.J.expand(T, -1, -1), self.parents)
        return joints + transl[:, None]


def load_amass_params(path):
    """Undo the axis changes of raw_pose_processing.py and return AMASS-frame parameters."""
    m = np.load(path, allow_pickle=True).item()
    poses = np.asarray(m['poses'], dtype=np.float32).reshape(-1, JOINTS_NUM, 3).copy()
    poses[..., 1:] *= -1                                             # undo reflect_pose_params
    trans = np.asarray(m['trans'], dtype=np.float32) @ M_HML         # undo trans_matrix + x flip
    pelvis = np.asarray(m['full_pose'][:, 0], dtype=np.float32).copy()
    pelvis[:, 0] *= -1                                               # undo full_pose x flip
    return poses, trans, pelvis


def to_model_frame(poses, trans, device):
    R = axis_angle_to_matrix(torch.from_numpy(poses).to(device))    # (T, 52, 3, 3)
    G = torch.from_numpy(G_WORLD).to(device)
    R[:, 0] = G @ R[:, 0]
    trans = torch.from_numpy(trans).to(device) @ G.T
    trans = trans - trans[:1]
    return R, trans


def slerp(q0, q1, w):
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin = torch.sin(theta)
    small = sin < 1e-6
    a = torch.where(small, 1 - w, torch.sin((1 - w) * theta) / sin.clamp(min=1e-6))
    b = torch.where(small, w, torch.sin(w * theta) / sin.clamp(min=1e-6))
    q = a * q0 + b * q1
    return q / q.norm(dim=-1, keepdim=True)


def resample(R, trans, fps):
    """Resample from SRC_FPS to fps: slerp for rotations, lerp for translation."""
    T = R.shape[0]
    if fps == SRC_FPS or T < 2:
        return R, trans
    T_new = int(np.floor((T - 1) * fps / SRC_FPS + 1e-6)) + 1
    s = torch.arange(T_new, device=R.device, dtype=torch.float32) * SRC_FPS / fps
    i0 = s.floor().long().clamp(max=T - 2)
    w = (s - i0).view(-1, 1)
    trans = (1 - w) * trans[i0] + w * trans[i0 + 1]
    q = matrix_to_quaternion(R)
    q = slerp(q[i0], q[i0 + 1], w.view(-1, 1, 1))
    return quaternion_to_matrix(q), trans


def mirror(R, trans):
    """Reflect x (world) and swap left/right joints."""
    S = torch.diag(torch.tensor([-1., 1., 1.], device=R.device))
    R_m = S @ R[:, MIRROR_PERM.to(R.device)] @ S
    trans_m = trans * torch.tensor([-1., 1., 1.], device=R.device)
    return R_m, trans_m


def motion_feats(R, trans, fk, fps):
    T = R.shape[0]
    positions = fk(R, trans)
    feet = positions[:, FOOT_IDX]
    feetv = torch.zeros(feet.shape[:2], device=R.device)
    feetv[:-1] = (feet[1:] - feet[:-1]).norm(dim=-1)
    contacts = (feetv < 0.01 * 30 / fps).float()
    rot6d = matrix_to_rotation_6d(R).reshape(T, JOINTS_NUM * 6)
    mofea319 = torch.cat([contacts, trans, rot6d], dim=1)
    assert mofea319.shape[1] == 319
    return mofea319.cpu().numpy().astype(np.float32)


def self_check(names, args, fk):
    import smplx
    smplx_model = smplx.SMPLX(model_path=os.path.dirname(args.smplx_path), ext='npz', gender='neutral',
                              num_betas=10, flat_hand_mean=True, num_expression_coeffs=10,
                              use_pca=False).eval().to(args.device)
    worst = dict(pelvis_offset_std=0., fk_vs_smplx=0., rot6d_roundtrip=0., mirror_twice=0.)
    for name in tqdm(names):
        poses, trans, pelvis = load_amass_params(pjoin(args.src_dir, name + '.npy'))
        # pelvis - trans must be a constant (J0 of the subject) if trans/full_pose are undone consistently
        worst['pelvis_offset_std'] = max(worst['pelvis_offset_std'], float((pelvis - trans).std(0).max()))
        R, tr = to_model_frame(poses, trans, args.device)
        R, tr = resample(R, tr, args.fps)
        with torch.no_grad():
            q = matrix_to_axis_angle(R).reshape(len(R), -1)
            out = smplx_model(betas=torch.zeros(len(R), 10, device=args.device), transl=tr,
                              global_orient=q[:, :3], body_pose=q[:, 3:66],
                              left_hand_pose=q[:, 66:111], right_hand_pose=q[:, 111:],
                              jaw_pose=torch.zeros(len(R), 3, device=args.device),
                              leye_pose=torch.zeros(len(R), 3, device=args.device),
                              reye_pose=torch.zeros(len(R), 3, device=args.device),
                              expression=torch.zeros(len(R), 10, device=args.device), return_verts=False)
        worst['fk_vs_smplx'] = max(worst['fk_vs_smplx'],
                                   float((out.joints[:, :55] - fk(R, tr)).abs().max()))
        fea = torch.from_numpy(motion_feats(R, tr, fk, args.fps)).to(args.device)
        R_dec = rotation_6d_to_matrix(fea[:, 7:].reshape(len(R), JOINTS_NUM, 6))
        worst['rot6d_roundtrip'] = max(worst['rot6d_roundtrip'], float((R_dec - R).abs().max()))
        R_mm, tr_mm = mirror(*mirror(R, tr))
        worst['mirror_twice'] = max(worst['mirror_twice'], float((R_mm - R).abs().max() + (tr_mm - tr).abs().max()))
    for k, v in worst.items():
        print(f'{k:18s} max = {v:.2e}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', default='./HumanML3D_52/joints')
    parser.add_argument('--out_dir', default='./motion319')
    parser.add_argument('--smplx_path', default='./body_models/smplx/SMPLX_NEUTRAL.npz',
                        help='SMPL-X neutral model file (.npz)')
    parser.add_argument('--fps', type=int, default=30, help='output fps; 20 keeps the source frames')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check', type=int, default=0, help='run the self-test on N clips and exit')
    parser.add_argument('--num', type=int, default=0, help='only convert the first N clips (0 = all)')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    # M*.npy written by raw_pose_processing.py are not used: mirrors are rebuilt here
    names = sorted(f[:-4] for f in os.listdir(args.src_dir) if f.endswith('.npy') and not f.startswith('M'))
    if args.num:
        names = names[:args.num]
    fk = SMPLXJoints(args.smplx_path, args.device)

    if not names:
        parser.error('No original motion dictionaries in --src_dir')
    if args.check:
        self_check(names[:args.check], args, fk)
        return

    os.makedirs(args.out_dir, exist_ok=False)
    frame_num, failed = 0, []
    for name in tqdm(names):
        try:
            poses, trans, _ = load_amass_params(pjoin(args.src_dir, name + '.npy'))
            with torch.no_grad():
                R, tr = to_model_frame(poses, trans, args.device)
                R, tr = resample(R, tr, args.fps)
                fea = motion_feats(R, tr, fk, args.fps)
                fea_m = motion_feats(*mirror(R, tr), fk, args.fps)
            np.save(pjoin(args.out_dir, name + '.npy'), fea)
            np.save(pjoin(args.out_dir, 'M' + name + '.npy'), fea_m)
            frame_num += 2 * len(fea)
        except Exception as e:
            failed.append(name)
            print(name, e)

    print('Clips: %d (+ mirrors), frames: %d, failed: %d' % (len(names) - len(failed), frame_num, len(failed)))
    if failed:
        print('failed:', failed)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
