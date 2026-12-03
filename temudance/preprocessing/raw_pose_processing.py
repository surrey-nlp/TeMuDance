"""Export the original 52-joint HumanML3D motion dictionaries and their mirrors."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

trans_matrix = np.array([[1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0],
                            [0.0, 1.0, 0.0]])
ex_fps = 20
SMPLH_JOINTS_NUM = 52
RIGHT_CHAIN = [2, 5, 8, 11, 14, 17, 19, 21]
LEFT_CHAIN = [1, 4, 7, 10, 13, 16, 18, 20]
LEFT_HAND_CHAIN = [22, 23, 24, 34, 35, 36, 25, 26, 27, 31, 32, 33, 28, 29, 30]
RIGHT_HAND_CHAIN = [43, 44, 45, 46, 47, 48, 40, 41, 42, 37, 38, 39, 49, 50, 51]
POSE_MIRROR_MAP = {r: l for r, l in zip(RIGHT_CHAIN + RIGHT_HAND_CHAIN, LEFT_CHAIN + LEFT_HAND_CHAIN)}
POSE_MIRROR_MAP.update({l: r for r, l in zip(RIGHT_CHAIN + RIGHT_HAND_CHAIN, LEFT_CHAIN + LEFT_HAND_CHAIN)})
POSE_MIRROR_INDEX = np.array([POSE_MIRROR_MAP.get(idx, idx) for idx in range(SMPLH_JOINTS_NUM)], dtype=np.int64)

def select_smplh_joints(data, joints_num=SMPLH_JOINTS_NUM):
    if data.ndim != 3 or data.shape[-1] != 3:
        raise ValueError(f"Expected joint data with shape (T, J, 3), got {data.shape}")
    if data.shape[1] < joints_num:
        raise ValueError(f"Expected at least {joints_num} joints, got {data.shape[1]}")
    return data[:, :joints_num].copy()

def swap_left_right(data):
    assert len(data.shape) == 3 and data.shape[-1] == 3
    data = data.copy()
    data[..., 0] *= -1
    tmp = data[:, RIGHT_CHAIN]
    data[:, RIGHT_CHAIN] = data[:, LEFT_CHAIN]
    data[:, LEFT_CHAIN] = tmp
    if data.shape[1] >= SMPLH_JOINTS_NUM:
        tmp = data[:, RIGHT_HAND_CHAIN]
        data[:, RIGHT_HAND_CHAIN] = data[:, LEFT_HAND_CHAIN]
        data[:, LEFT_HAND_CHAIN] = tmp
    return data

def reflect_pose_params(poses):
    poses = poses.copy().reshape(len(poses), -1, 3)
    if poses.shape[1] < SMPLH_JOINTS_NUM:
        raise ValueError(f"Expected at least {SMPLH_JOINTS_NUM} pose joints, got {poses.shape[1]}")
    poses[..., 1] *= -1
    poses[..., 2] *= -1
    return poses[:, :SMPLH_JOINTS_NUM].reshape(len(poses), -1)

def swap_left_right_pose(poses):
    poses = reflect_pose_params(poses).reshape(len(poses), SMPLH_JOINTS_NUM, 3)
    poses = poses[:, POSE_MIRROR_INDEX]
    return poses.reshape(len(poses), -1)

def swap_left_right_trans(trans):
    trans = trans.copy()
    trans[..., 0] *= -1
    return trans

def slice_motion(motion, start_idx=None, end_idx=None):
    end_idx = None if end_idx == -1 else end_idx
    return {key: value[start_idx:end_idx].copy() for key, value in motion.items()}

def mirror_motion(motion):
    return {
        'full_pose': swap_left_right(motion['full_pose']),
        'poses': swap_left_right_pose(motion['poses']),
        'trans': swap_left_right_trans(motion['trans']),
    }



@lru_cache(maxsize=2)
def body_model(root, gender, device):
    from human_body_prior.body_model.body_model import BodyModel
    return BodyModel(bm_fname=str(root / 'smplh' / gender / 'model.npz'), num_betas=10,
                     num_dmpls=8, dmpl_fname=str(root / 'dmpls' / gender / 'model.npz')).to(device).eval()


@torch.inference_mode()
def from_amass(path, models, device):
    with np.load(path, allow_pickle=False) as raw:
        stride = max(1, int(float(raw['mocap_framerate']) / ex_fps))
        poses = raw['poses'][::stride].copy()
        trans = raw['trans'][::stride].copy()
        shape = raw['betas'][:10]
        gender = raw['gender'].item()
    if isinstance(gender, bytes):
        gender = gender.decode('utf-8')
    model = body_model(models, 'male' if str(gender).lower() == 'male' else 'female', device)
    frames = []
    for start in range(0, len(trans), 128):
        rot = torch.as_tensor(poses[start:start+128], device=device, dtype=torch.float32)
        pos = torch.as_tensor(trans[start:start+128], device=device, dtype=torch.float32)
        betas = torch.as_tensor(shape, device=device, dtype=torch.float32).expand(len(rot), -1)
        body = model(root_orient=rot[:, :3], pose_body=rot[:, 3:66], pose_hand=rot[:, 66:],
                     trans=pos, betas=betas)
        frames.append(select_smplh_joints(body.Jtr.cpu().numpy()))
    return {'full_pose': np.concatenate(frames), 'poses': poses, 'trans': trans @ trans_matrix}


def convert(args):
    with (args.humanml_root / 'index.csv').open() as file:
        records = list(csv.DictReader(file))
    if args.id:
        wanted = set(args.id)
        records = [r for r in records if Path(r['new_name']).stem in wanted]
        if {Path(r['new_name']).stem for r in records} != wanted:
            raise ValueError('A requested clip ID is missing from index.csv')
    args.output.mkdir(parents=True, exist_ok=False)
    # Preserve the trimming and end=-1 behavior of the original 52-joint export.
    trims = {'Eyes_Japan_Dataset': 90, 'MPI_HDM05': 90, 'TotalCapture': 30,
             'MPI_Limits': 30, 'Transitions_mocap': 15}
    skipped = {}
    for record in tqdm(records):
        rel = Path(record['source_path']).relative_to('pose_data')
        name = record['new_name']
        if 'humanact12' in rel.parts:
            skipped[name] = 'outside the AMASS subset'
            continue
        motion = None
        cached = args.humanml_root / 'pose_data' / rel
        if args.trust_pose_cache and cached.is_file():
            obj = np.load(cached, allow_pickle=True)
            if obj.dtype == object and obj.shape == ():
                item = obj.item()
                if item['full_pose'].shape[1] >= SMPLH_JOINTS_NUM:
                    motion = {'full_pose': select_smplh_joints(item['full_pose']),
                              'poses': np.asarray(item['poses']), 'trans': np.asarray(item['trans'])}
        if motion is None:
            path = args.amass / rel.with_suffix('.npz')
            if not path.is_file():
                skipped[name] = 'missing AMASS source'
                continue
            motion = from_amass(path, args.body_models, args.device)
        motion = slice_motion(motion, trims.get(rel.parts[0], 0), None)
        motion = slice_motion(motion, int(record['start_frame']), int(record['end_frame']))
        if not len(motion['trans']):
            skipped[name] = 'empty interval'
            continue
        motion['full_pose'][..., 0] *= -1
        motion['poses'] = reflect_pose_params(motion['poses'])
        motion['trans'][..., 0] *= -1
        np.save(args.output / name, motion, allow_pickle=True)
        np.save(args.output / ('M' + name), mirror_motion(motion), allow_pickle=True)
    completed = len(records) - len(skipped)
    (args.output / 'conversion.json').write_text(json.dumps(dict(converted=completed, skipped=skipped), indent=2))
    print(f'Exported {completed} original clips and their mirrors. See conversion.json for skipped IDs.')
    if not completed or (args.id and skipped):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanml-root', required=True, type=Path, help='HumanML3D checkout with index.csv')
    parser.add_argument('--amass', required=True, type=Path)
    parser.add_argument('--body-models', required=True, type=Path, help='Directory containing smplh/ and dmpls/')
    parser.add_argument('--output', required=True, type=Path, help='New directory for 52-joint motion dictionaries')
    parser.add_argument('--id', action='append', help='Optional original clip ID, repeatable')
    parser.add_argument('--trust-pose-cache', action='store_true', help='Read existing trusted local pose_data dictionaries')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    convert(args)
