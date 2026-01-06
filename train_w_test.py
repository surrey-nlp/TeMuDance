import glob
import os
from functools import cmp_to_key
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import pickle
import shutil

import numpy as np
import torch
from tqdm import tqdm
from eval.eval_beat import calc_ba_score
from eval.eval_pfc import calc_physical_score
from transformers import AutoTokenizer, CLIPModel
import json
import pdb
import math

from eval.eval_metrics import calc_and_save_feats, quantized_metrics




# sort filenames that look like songname_slice{number}.ext
key_func = lambda x: int(os.path.splitext(x)[0].split("_")[-1].split("slice")[-1])
test_list = ["063", "132", "143", "036", "098", "198", "012", "211", "193", "179", "065", "137", "161", "092",  "037", "109", "204", "144"]
def stringintcmp_(a, b):
    aa, bb = "".join(a.split("_")[:-1]), "".join(b.split("_")[:-1])
    ka, kb = key_func(a), key_func(b)
    if aa < bb:
        return -1
    if aa > bb:
        return 1
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


stringintkey = cmp_to_key(stringintcmp_)



def test(model,opt,epoch):
    all_cond = []
    all_filenames = []
    all_text_fea = []
    all_cls_fea = []
    all_text_raw = []
    music_dir = opt.data_path+'test_all/wav2clip_fea'
    music_basic_dir = opt.data_path+'test_all/Basic_music_fea/sftf'

    motion_save_dir = "test/motions"
    feature_type = "baseline"
    json_file = opt.genre_json
    name_to_style = {}
    
    wav_fea =  sorted(glob.glob(os.path.join(music_dir,'*.pkl')), key=stringintkey)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    with open(json_file, 'r') as file:
        styles = json.load(file)
    name_to_style = {music['filename']: music['style2'] for music in styles}
    for idx in test_list:
        cond_list = []
        file_list= []
        text_list=[]
        cls_list=[]
        for wavs in wav_fea:
            if idx not in wavs:
                continue
            filename = os.path.basename(wavs)
            wav_basic = os.path.join(music_basic_dir,filename).split('.')[0]+'.npy'
            reps = pickle.load(open(wavs, "rb"))[0]
            reps_basic = np.load(wav_basic).T
            reps =  np.concatenate((reps, reps_basic), axis=-1)
            cond_list.append(reps)
            wav_name = os.path.join(wavs.split(feature_type)[0],'wavs_sliced',filename.split('.')[0]+'.wav')
            file_list.append(wav_name)
            save_name = filename.split('_')[0]
            genre = name_to_style[save_name]
            prompt1 = 'This is a '
            prompt2 = ' type of music.'
            y_g = [prompt1 + genre + prompt2]
            inputs = tokenizer(y_g, padding=True, return_tensors="pt")
            text_embeddings = clip_model.get_text_features(**inputs)
            cls_list.append(text_embeddings[0].detach().numpy())
            if opt.finetune:
                y = ['a person walks in a counter counterclockwise direction.']
            else:
                y = ['']
            text_list.append(y)

        cond_list = torch.from_numpy(np.array(cond_list))
        cls_list = torch.from_numpy(np.array(cls_list))
        all_cond.append(cond_list)
        all_filenames.append(file_list)
        all_text_fea.append(text_list)
        all_cls_fea.append(cls_list)
        print(idx,len(file_list))

    if opt.finetune:
        save_render = 'render_lora/render_sample_'+str(epoch)
    else:
        save_render = 'render2/render_sample_'+str(epoch)
    #print("Predict..")
    model.eval()
    #print("Generating dances")
    for i in range(len(all_cond)):
        data_tuple = None, all_cond[i], all_filenames[i], all_text_fea[i], all_cls_fea[i]
        render_count = 2
        model.render_sample(
            data_tuple, 
            "test", 
            save_render,
            render_count=render_count, 
            fk_out=motion_save_dir, 
            render=True,
        )

    


