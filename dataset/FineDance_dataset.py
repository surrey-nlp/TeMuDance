import torch
from torch.utils import data
import numpy as np
import os
from tqdm import tqdm
import json
import pdb
import pickle
import sys
import librosa as lr
import soundfile as sf
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer, CLIPModel
import glob

sys.path.insert(0,'.')

SMPL_JOINTS_FLIP_PERM = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]

SMPLX_JOINTS_FLIP_PERM = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13,
                        15, 17, 16, 19, 18, 21, 20, 22, 24, 23,
                        40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
                        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
SMPLX_POSE_FLIP_PERM = []
for i in SMPLX_JOINTS_FLIP_PERM:
    SMPLX_POSE_FLIP_PERM.append(3*i)
    SMPLX_POSE_FLIP_PERM.append(3*i+1)
    SMPLX_POSE_FLIP_PERM.append(3*i+2)

def flip_pose(pose):
    #Flip pose.The flipping is based on SMPLX parameters.
    pose = pose[:,SMPLX_POSE_FLIP_PERM]
    # we also negate the second and the third dimension of the axis-angle
    pose[:,1::3] = -pose[:,1::3]
    pose[:,2::3] = -pose[:,2::3]
    return pose

def get_train_test_list(datasplit):
        all_list = []
        train_list = []
        for i in range(1,212):
            all_list.append(str(i).zfill(3))
        
        if datasplit == "cross_genre":
            test_list = ["063", "132", "143", "036", "098", "198", "130", "012", "211", "193", "179", "065", "137", "161", "092", "037", "109", "204", "144"]
            ignor_list = ["116", "117", "118", "119", "120", "121", "122", "123", "202"]+["130"]
        elif datasplit == "cross_dancer":
            test_list = ['001','002','003','004','005','006','007','008','009','010','011','012','013','124','126','128','130','132']
            ignor_list = ['115','117','119','121','122','135','137','139','141','143','145','147'] + ["116", "118", "120", "123", "202", "159"]+["130"]       # 前一个列表为val set，后一个列表为ignore set
        else:
            raise("error of data split!")
        for one in all_list:
            if one not in test_list:
                if one not in ignor_list:
                    train_list.append(one)
        return train_list, test_list, ignor_list

def tem_data():
        train_list = ['014','015','016','017']
        test_list = ['063']
        ignor_list =[]

        return train_list, test_list, ignor_list


def _sanitize_music_array(arr: np.ndarray) -> np.ndarray:
    """把复数特征转幅度，并清洗 NaN/Inf，返回 float32。"""
    arr = np.asarray(arr)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

class FineDanceTestLoader(data.Dataset):
    def __init__(self, opt):
        super().__init__()
        self.motion_dir = os.path.join(opt.data_path, "test_all/motions_sliced")
        self.music_dir = os.path.join(opt.data_path, "test_all/wav2clip_fea")
        self.music_basic_dir = os.path.join(opt.data_path, "test_all/Basic_music_fea/sftf")
        self.genre_json = opt.genre_json
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.feature_type = "baseline"

        with open(self.genre_json, 'r') as f:
            styles = json.load(f)
        self.name_to_style = {m['filename']: m['style2'] for m in styles}

        self.wav_fea = sorted(
            glob.glob(os.path.join(self.music_dir, "*.pkl")),
            key=lambda x: int(os.path.splitext(x)[0].split("_")[-1].split("slice")[-1])
        )

        self.samples = []
        train_list, test_list, ignor_list = get_train_test_list("cross_genre")

        for idx in test_list:
            for wav_path in self.wav_fea:
                if idx not in wav_path:
                    continue
                filename = os.path.basename(wav_path)
                basic_path = os.path.join(self.music_basic_dir, filename).split('.')[0] + '.npy'

                # ---- motion ----
                motion = np.load(os.path.join(self.motion_dir, filename), allow_pickle=True)
                motion = motion.astype(np.float32, copy=False)
                motion = np.nan_to_num(motion, nan=0.0, posinf=0.0, neginf=0.0)

                # ---- music: wav2clip + basic ----
                reps = pickle.load(open(wav_path, "rb"))[0]
                reps_basic = np.load(basic_path).T
                reps = _sanitize_music_array(reps)
                reps_basic = _sanitize_music_array(reps_basic)
                reps = np.concatenate((reps, reps_basic), axis=-1)

                # ---- text (genre prompt) ----
                save_name = filename.split('_')[0]
                genre = self.name_to_style[save_name]
                prompt = f"This is a {genre} type of music."
                inputs = self.tokenizer([prompt], padding=True, return_tensors="pt")
                text_embeddings = self.clip_model.get_text_features(**inputs)[0].detach().numpy().astype(np.float32, copy=False)

                self.samples.append({
                    "motion" : torch.from_numpy(motion).float(),
                    "cond": torch.from_numpy(reps).float(),
                    "text": torch.from_numpy(text_embeddings).float(),
                    "fname": filename
                })

        print(f"[FineDanceTestLoader] Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s["motion"], s["cond"], s["fname"], s["text"] 



class FineDance_Smpl(data.Dataset):
    def __init__(self, args, istrain):
        self.motion_dir =args.motion_dir
        self.music_dir = args.music_dir
        self.istrain = istrain
        self.seq_len = args.full_seq_len
        slide = args.full_seq_len // args.windows
        json_file = args.genre_json
        total_length = 0            # 将数据集中的所有motion用同一个index索引
        self.motion_index = []
        self.music_index = []
        self.text_all  = []
        self.text_raw  = []

        self.name = []
        self.genre = {}
        motion_all = []
        music_all = []
        
        train_list, test_list, ignor_list = get_train_test_list(args.datasplit)
        #train_list, test_list, ignor_list = tem_data()
        
        if self.istrain:
            self.datalist= train_list
        else:
            self.datalist = test_list

        with open(json_file, 'r') as file:
            styles = json.load(file)
        self.name_to_style = {music['filename']: music['style2'] for music in styles}

        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
            
        for name in tqdm(self.datalist):
            #if len(self.motion_index) >=50:
            #    continue
            save_name = name
            name = name + ".npy"
            if name[:-4] in ignor_list:
                continue
            motion = np.load(os.path.join(self.motion_dir, name))
            music = np.load(os.path.join(self.music_dir, name))

            #add the basic music
            stft_music = np.load(os.path.join(args.data_path,'Basic_music_fea/stft', name)).T
            music_basic = stft_music

            if len(music_basic) < len(music):
                music = music[:len(music_basic)]

            min_all_len = min(motion.shape[0], music.shape[0])
            motion = motion[:min_all_len]
            if motion.shape[-1] == 168:
                motion = np.concatenate([motion[:,:69], motion[:,78:]], axis=1)     # 22,  25
            elif motion.shape[-1] == 319:
                pass
            elif motion.shape[-1] == 315:
                pass
                # motion = np.concatenate([motion[:,:135], motion[:,153:]], axis=1)    #
            else:
                raise("input motion shape error! not 168 or 319!")
            music = music[:min_all_len]         # motion = motion[:min_all_len]
            music_basic = music_basic[:min_all_len]  
            music = np.concatenate((music, music_basic), axis=1)
            nums = (min_all_len-self.seq_len) // slide + 1          # 舍弃了最后一段不满seq_len的motion
            if self.istrain:
                clip_index = []
                for i in range(nums):
                    motion_clip = motion[i * slide: i * slide + self.seq_len]
                    if motion_clip.std(axis=0).mean() > 0.07:           # 判断是否为有效motion，如果耗费时间，可以考虑删掉
                        clip_index.append(i)
                index = np.array(clip_index) * slide + total_length     # index 为有效片段的启示下标
                index_ = np.array(clip_index) * slide
            else:
                index = np.arange(nums) * slide + total_length
                index_ = np.arange(nums) * slide 

            motion_all.append(motion)
            music_all.append(music)
            if args.mix:
                motion_index = []
                music_index = []
                num = (len(index) - 1) // 8 + 1
                for i in range(num):
                    motion_index_tmp, music_index_tmp = np.meshgrid(index[i*8:(i+1)*8], index[i*8:(i+1)*8])         # 这里i有问题？似乎没有
                    motion_index += motion_index_tmp.reshape((-1)).tolist()
                    music_index += music_index_tmp.reshape((-1)).tolist()
                    index_tmp = np.meshgrid(index_[i*8:(i+1)*8])
                    index_ += index_tmp.reshape((-1)).tolist()
                    

            else:
                motion_index = index.tolist()
                music_index = index.tolist()
                index_ = index_.tolist()
            

            genre = self.name_to_style[save_name]
            prompt1 = 'This is a '
            prompt2 = ' type of music.'
            y = [prompt1 + genre + prompt2]
            inputs = tokenizer(y, padding=True, return_tensors="pt")
            text_embeddings = model.get_text_features(**inputs)
            
            for i in index_:
                self.text_all.append(text_embeddings.detach().numpy())
                self.text_raw.append(y)


            index_ = [save_name + "_" + str(element).zfill(5) for element in index_]
            self.motion_index += motion_index
            self.music_index += music_index
            total_length += min_all_len
            self.name += index_

        self.text_all =  np.concatenate(self.text_all, axis=0).astype(np.float32)
        self.motion = np.concatenate(motion_all, axis=0).astype(np.float32)
        self.music = np.concatenate(music_all, axis=0).astype(np.float32)
        self.len = len(self.motion_index)
        print(f'FineDance has {self.len} samples..')

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        motion_index = self.motion_index[index]
        music_index = self.music_index[index]
        motion = self.motion[motion_index:motion_index+self.seq_len]
        if motion.shape[-1] == 319 or motion.shape[-1] == 139:
            motion[:, 4:7]  = motion[:, 4:7] - motion[:1, 4:7]           # The first 4 dimension are foot contact
        else:
            motion[:, :3] = motion[:, :3] - motion[:1, :3]
        music = self.music[music_index:music_index+self.seq_len]
        filename = self.name[index]
        # if np.random.rand(1) > 0.5:
        #     motion = motion[:,self.mirror_idx]
        text = self.text_all[index]
        raw_text = self.text_raw[index]
        return motion, music, filename, text, raw_text

    

if __name__ == '__main__':
    data_split = {}
    all_list = []
    train_list = []
    for i in range(1,212):
        all_list.append(str(i).zfill(3))
    test_list = ["063", "132", "143", "036", "098", "198", "130", "012", "211", "193", "179", "065", "137", "161", "092", "120", "037", "109", "204", "144"]
    val_list = ["116", "117", "118", "119", "120", "121", "122", "123", "202"]
    for one in all_list:
        if one not in test_list:
            if one not in val_list:
                train_list.append(one)

    data_split["train"] = train_list
    data_split["test"] = test_list
    data_split["val"] = val_list
    data_split["ignore"] =  ["130"]

    with open("data_crossgenre.json", "w") as f:
        json.dump(data_split,f) 


    print(train_list)