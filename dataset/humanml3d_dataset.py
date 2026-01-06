# data/humanml3d_dataset.py
import os, numpy as np, torch
from torch.utils.data import Dataset
import pdb 
import codecs as cs
from os.path import join as pjoin
import random
from tqdm import tqdm


def compute_facing_vector(joints, joint_names=None, return_label=False):
    """
    Estimate facing direction from 3D joint positions.
    
    Args:
        joints: (J, 3) or (F, J, 3) ndarray, SMPL-style joint positions.
        joint_names: list of joint names; if provided, use names instead of indices.
        return_label: if True, return human-readable direction like 'Z+', 'X-'

    Returns:
        facing_vector: (3,) or (F, 3) numpy array
    """
    # Assume SMPL-style joint index if no names
    if joint_names:
        joint_idx = lambda name: joint_names.index(name)
        pelvis = joints[..., joint_idx('pelvis'), :]
        left_hip = joints[..., joint_idx('left_hip'), :]
        right_hip = joints[..., joint_idx('right_hip'), :]
        spine = joints[..., joint_idx('spine1'), :]
    else:
        pelvis = joints[..., 0, :]
        left_hip = joints[..., 1, :]
        right_hip = joints[..., 2, :]
        spine = joints[..., 3, :]

    # Step 1: compute hip axis (right - left)
    hip_axis = right_hip - left_hip
    hip_axis /= np.linalg.norm(hip_axis, axis=-1, keepdims=True)

    # Step 2: compute spine vector (spine - pelvis)
    spine_axis = spine - pelvis
    spine_axis /= np.linalg.norm(spine_axis, axis=-1, keepdims=True)

    # Step 3: facing = cross(hip, spine)
    facing = np.cross(hip_axis, spine_axis)
    facing /= np.linalg.norm(facing, axis=-1, keepdims=True)

    if return_label:
        # Average facing direction if multiple frames
        if facing.ndim == 2:
            facing_mean = facing.mean(axis=0)
        else:
            facing_mean = facing

        axis = ['X+', 'X-', 'Y+', 'Y-', 'Z+', 'Z-']
        base = np.eye(3)
        signs = [1, -1, 1, -1, 1, -1]
        dot_values = [np.dot(facing_mean, s * b) for s, b in zip(signs, base.repeat(2, axis=0))]
        return axis[np.argmax(dot_values)]

    return facing  


class HumanML3D(Dataset):
    def __init__(self, args, split='train', unit=4,
                 mean=None, std=None, max_len=200):
        self.names = open(os.path.join(args.lora_dir, f'{split}.txt')).read().split()
        self.mdir   = os.path.join(args.lora_dir, 'motion319')
        self.tdir   = os.path.join(args.lora_dir, 'texts')
        self.unit   = unit
        self.mean   = np.load(mean) if mean else None
        self.std    = np.load(std)  if std  else None
        self.max_len = max_len
        self.max_motion_length = 120
        self.cond_len = 193 + 512
        min_motion_len = 120
        self.max_length = 20
        self.pointer = 0
        num = 0
        #keywords = ['leg', 'arm', 'kick', 'raise', 'spin', 'turn', 'twist', 'jump', 'pose', 'bend', 'stretch', 
        #    'wave', 'circle', 'balance', 'step', 'groove', 'elbow', 'knee']
        keywords = ['arm','elbow']

        self.cache_data = {}
        cache_file = os.path.join(args.cache_dir, f"{split}_cached.pt")
        if os.path.exists(cache_file):
            self.cache_data = torch.load(cache_file)
            self.new_name_list = self.cache_data['name_list']
            self.data_dict = self.cache_data['dict']
        else:
            self.data_dict = {}
            self.new_name_list = []
            os.makedirs(args.cache_dir, exist_ok=True)
            for name in tqdm(self.names):
                with cs.open(pjoin(self.tdir, name + '.txt')) as f:
                    text_list = []
                    for line in f.readlines():
                        line_split = line.strip().split('#')
                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        text_list.append(caption)
                    text = random.choice(text_list)
                    #inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt").to(device)
                    #with torch.no_grad():
                    #    text_embeddings = clip_model.get_text_features(**inputs).cpu()
                if any(kw in text.lower() for kw in keywords) or 1==1:
                    num += 1
                    motion = np.load(pjoin(self.mdir, name + '.npy'))
                    m_length = len(motion)
                    
                    if m_length < min_motion_len or (m_length >= 200):
                        continue
                    if m_length> self.max_motion_length:
                        indices = np.linspace(0, m_length-1, self.max_motion_length).astype(int)
                        motion = motion[indices]


                    else:
                        motion = np.concatenate([motion, np.zeros((self.max_motion_length - m_length, motion.shape[1]))], axis=0)    
                    #print(motion.shape)
                    self.data_dict[name] = {'motion': motion,
                                            'text': text}
                    self.new_name_list.append(name) 
            self.cache_data['dict'] = self.data_dict
            self.cache_data['name_list'] = self.new_name_list
            torch.save(self.cache_data, cache_file)
        self.len = len(self.cache_data['name_list'])
               
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        name = self.new_name_list[index]
        x = self.data_dict[name]['motion'].astype(np.float32)  
        motion = torch.from_numpy(x)
        text = self.data_dict[name]['text']
        
        return motion, name, text