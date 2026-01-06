# -*- coding: utf-8 -*-
from datetime import datetime
import os, glob, pickle, json
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
from tempfile import TemporaryDirectory
from collections import OrderedDict
from functools import cmp_to_key
import pdb

# === 你已有依赖（与简洁脚本一致）===
from motion_loaders.dataset_motion_loader import get_dataset_motion_loader
from utils.get_opt import get_opt
from utils.metrics import (
    euclidean_distance_matrix,
    calculate_top_k,
    calculate_activation_statistics,
    calculate_frechet_distance,
    calculate_diversity,
    calculate_multimodality,
)
from networks.evaluator_wrapper import EvaluatorModelWrapper
from motion_loaders.motion_process import process_file

# === 你的模型 ===
from train_seq import EDGE
from args import FineDance_parse_test_opt

torch.multiprocessing.set_sharing_strategy('file_system')

# 用你原来的 CLIP 提 genre 特征
from transformers import AutoTokenizer, CLIPModel

# ----------------- 固定形状相关常量 -----------------
T_FIXED = 120                # 统一 120 帧
MUSIC_DIM = 512 + 193        # wav2clip(512) + basic_music(193)

# ----------------- 一些 test() 里用到的排序工具 -----------------
key_func = lambda x: int(os.path.splitext(x)[0].split("_")[-1].split("slice")[-1])

def stringintcmp_(a, b):
    aa, bb = "".join(a.split("_")[:-1]), "".join(b.split("_")[:-1])
    ka, kb = key_func(a), key_func(b)
    if aa < bb: return -1
    if aa > bb: return 1
    if ka < kb: return -1
    if ka > kb: return 1
    return 0

stringintkey = cmp_to_key(stringintcmp_)

# ----------------- 全局音乐 / genre 特征池 -----------------
_MUSIC_POOL = {
    "cond": None,   # [N, T_FIXED, MUSIC_DIM]
    "cls":  None,   # [N, 512]
}

def build_music_pool(opt):
    """
    构建一个音乐特征池：
    - wav2clip_fea:   512 维
    - Basic_music_fea/sftf: 193 维
    - 拼成 [T, 705]，截断/补齐到 T_FIXED 帧
    同时根据 genre_json 构造对应的 CLIP 文本特征。
    """
    global _MUSIC_POOL

    music_dir = os.path.join(opt.data_path, "test_all", "wav2clip_fea")
    music_basic_dir = os.path.join(opt.data_path, "test_all", "Basic_music_fea", "sftf")
    json_file = opt.genre_json

    # 读 genre json：filename -> style2
    with open(json_file, 'r') as f:
        styles = json.load(f)
    name_to_style = {m["filename"]: m["style2"] for m in styles}

    # 所有 wav2clip 特征文件
    wav_fea = sorted(glob.glob(os.path.join(music_dir, "*.pkl")), key=stringintkey)
    if len(wav_fea) == 0:
        raise RuntimeError(f"[build_music_pool] 在 {music_dir} 下没有找到任何 .pkl 音乐特征")

    print(f"[build_music_pool] 找到 {len(wav_fea)} 个 wav2clip 特征文件")

    # 初始化 CLIP model/tokenizer
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    clip_device = torch.device("cpu")
    clip_model = clip_model.to(clip_device)

    cond_list = []
    cls_list = []

    for wavs in wav_fea:
        filename = os.path.basename(wavs)      # e.g. "063_XXX_slice0.pkl"
        save_name = filename.split("_")[0]     # e.g. "063"

        # ---------- cond 特征 ----------
        reps = pickle.load(open(wavs, "rb"))[0]   # [T, 512]
        wav_basic = os.path.join(music_basic_dir, filename).split('.')[0] + '.npy'
        reps_basic = np.load(wav_basic).T         # [T, 193]
        reps_all = np.concatenate((reps, reps_basic), axis=-1)  # [T, 705]

        # 对齐到 T_FIXED 帧
        if reps_all.shape[0] >= T_FIXED:
            reps_all = reps_all[:T_FIXED]
        else:
            pad_t = T_FIXED - reps_all.shape[0]
            reps_all = np.concatenate(
                [reps_all, np.repeat(reps_all[-1:, :], pad_t, axis=0)],
                axis=0
            )  # [T_FIXED, 705]

        cond_list.append(torch.from_numpy(reps_all).float())    # [T_FIXED, 705]

        # ---------- genre -> CLIP 文本特征 ----------
        genre = name_to_style.get(save_name, None)
        if genre is None:
            prompt = "This is a music."
        else:
            prompt = f"This is a {genre} type of music."
        inputs = tokenizer([prompt], padding=True, return_tensors="pt").to(clip_device)
        text_embeddings = clip_model.get_text_features(**inputs)  # [1,512]
        cls_list.append(text_embeddings[0].detach().cpu())

    _MUSIC_POOL["cond"] = torch.stack(cond_list, dim=0)  # [N,T_FIXED,MUSIC_DIM]
    _MUSIC_POOL["cls"]  = torch.stack(cls_list,  dim=0)  # [N,512]

    print(f"[build_music_pool] cond pool: {_MUSIC_POOL['cond'].shape}, "
          f"cls pool: {_MUSIC_POOL['cls'].shape}")

def sample_music_and_cls(B):
    """
    从音乐池里随机采样 B 条 cond 和 cls。
    返回:
      cond: [B,T_FIXED,MUSIC_DIM]
      cls : [B,512]
    """
    cond_pool = _MUSIC_POOL["cond"]   # [N,T,D]
    cls_pool  = _MUSIC_POOL["cls"]    # [N,512]
    if cond_pool is None or cls_pool is None:
        raise RuntimeError("[sample_music_and_cls] MUSIC_POOL 还没初始化，请先调用 build_music_pool(opt)")

    N = cond_pool.shape[0]
    idx = torch.randint(low=0, high=N, size=(B,))
    cond = cond_pool[idx].clone()   # [B,T,D]
    cls  = cls_pool[idx].clone()    # [B,512]
    return cond, cls

# ============ 读回 EDGE 输出 ============

def _read_one_by_prefix(root_dir, prefix, T=T_FIXED):
    """
    根据前缀精确读取一条生成的动作文件
    支持 .npy .npz .pkl
    这里用 *{prefix}*，兼容前面有 split 前缀的情况
    """
    pats = [f"*{prefix}*.npy", f"*{prefix}*.npz", f"*{prefix}*.pkl"]
    files = []
    for pat in pats:
        files += glob.glob(os.path.join(root_dir, "**", pat), recursive=True)
    if not files:
        raise FileNotFoundError(f"在 {root_dir} 未找到匹配前缀 {prefix} 的生成文件")
    f = sorted(files)[0]

    if f.endswith(".npy"):
        a = np.load(f, allow_pickle=True)
    elif f.endswith(".npz"):
        z = np.load(f)
        a = z["motion"] if "motion" in z else z[list(z.files)[0]]
    else:  # pkl
        with open(f, "rb") as fh:
            obj = pickle.load(fh)
        if isinstance(obj, dict):
            # 你的 pkl 里有 ['smpl_poses','smpl_trans','full_pose']
            a = obj['full_pose']   # [T,55,3] 或类似
        else:
            a = obj
    return a

def _read_motions_by_names(root_dir, name_list, T=T_FIXED):
    """按 name_list 顺序逐条读取生成动作"""
    mats = [_read_one_by_prefix(root_dir, n, T=T) for n in name_list]  # 每条 [T,J,3]
    return torch.from_numpy(np.stack(mats, 0)).float()  # [B,T,J,3]

# 暂时先取前 22 个关节（后续你可以用真正的 BODY_22_IDX 替换）
def _take_first_22(m_full):
    """[B,T,J,C] -> [B,T,22,C]"""
    return m_full[:, :, :22, :]

# ============ 文本 -> EDGE.render_sample -> 读回动作 ============

@torch.no_grad()
def edge_generate_from_text_via_render(edge_model,
                                       text_list,
                                       start_index=0,
                                       save_dir="test_text",
                                       render=True):
    """
    文本 -> EDGE.render_sample -> 读取落盘 -> 返回 [B,120,J,3], m_lens=120

    - cond: 从 FineDance test_all 随机采样的音乐特征 [B,120,MUSIC_DIM]
    - text: List[List[str]]
    - cls_t: 对应音乐 genre 的 CLIP 文本特征 [B,512]
    - start_index: 全局偏移，用来生成不重复的 edge_xxxxxx 名称
    - save_dir: 输出目录（同时保存 pkl 和 gif）
    """
    B = len(text_list)

    # 使用真实音乐 cond 和 genre CLIP
    cond, cls_dummy = sample_music_and_cls(B)  # cond: [B,T,D], cls: [B,512]，都在 CPU

    # 关键：根据 start_index 生成全局唯一的名字
    name_list = [f"edge_{start_index + k:06d}" for k in range(B)]
    wav_names = [n + ".wav" for n in name_list]
    text_fea = [[t] for t in text_list]

    os.makedirs(save_dir, exist_ok=True)

    data_tuple = (None, cond, wav_names, text_fea, cls_dummy)

    edge_model.render_sample(
        data_tuple,
        "test",         # split
        save_dir,       # save_render
        render_count=-1,
        fk_out=save_dir,
        mode="normal",
        render=render,  # 需要 gif 就 True，只评估就 False
    )

    motions_full = _read_motions_by_names(save_dir, name_list, T=T_FIXED)  # [B,T,J,3]
    out_lengths = torch.full((B,), T_FIXED, dtype=torch.long)
    return motions_full, out_lengths

# ============ 22 关节 xyz -> 263 特征 ============

def pose22xyz_to_feat263_one(seq_xyz_22, feet_thre=0.002):
    """
    seq_xyz_22: (T,22,3) numpy 或 tensor.cpu().numpy()
    return: (T,263) numpy
    """
    if hasattr(seq_xyz_22, "detach"):
        seq_xyz_22 = seq_xyz_22.detach().cpu().numpy()
    seq_xyz_22 = np.asarray(seq_xyz_22, dtype=np.float32)

    out = process_file(seq_xyz_22, feet_thre)

    feats = out[0] if isinstance(out, (tuple, list)) else out  # (T-1,263)
    feats = np.asarray(feats, dtype=np.float32)

    if feats.ndim != 2:
        raise RuntimeError(f"process_file 返回维度不对: {feats.shape}, 期望 (T-1, 263)")

    if feats.shape[0] + 1 != T_FIXED:
        if feats.shape[0] >= T_FIXED:
            feats = feats[:T_FIXED]
        else:
            pad_t = T_FIXED - feats.shape[0]
            feats = np.pad(feats, ((pad_t, 0), (0, 0)), mode="edge")
    else:
        feats = np.pad(feats, ((1, 0), (0, 0)), mode="edge")

    return feats  # (T_FIXED, 263)

def batch_pose22xyz_to_feat263(batch_xyz_22):  # [B,T,22,3]
    B, T, J, C = batch_xyz_22.shape
    outs = []
    for b in range(B):
        feats = pose22xyz_to_feat263_one(batch_xyz_22[b])
        outs.append(torch.from_numpy(feats).float())
    return torch.stack(outs, dim=0)  # [B,T,263]

# ============ 自定义 loader: 把 EDGE 接到评测流水线 ============

class EdgeTextOnlyIterable(IterableDataset):
    """
    遍历 base_loader 的 batch, 提文本, 用 EDGE+真实音乐生成 120 帧,
    截 22 关节, 转成 263 特征, 再按 HumanML 方式归一化
    返回: (word, pos, None, sent_lens, motions, m_lens, None)
    """
    def __init__(self, edge_model, base_loader, num_samples_limit=None,
                 save_dir="test_text", render=False):
        super().__init__()
        self.edge_model = edge_model
        self.base_loader = base_loader
        self.num_samples_limit = num_samples_limit
        self.save_dir = save_dir
        self.render = render

    def __iter__(self):
        yielded = 0  # 用作全局 sample 计数，生成不重名的 edge_xxxxxx
        with torch.no_grad():
            for batch in self.base_loader:
                word_embs, pos_ohot, raw_text, sent_lens, _, _, _ = batch
                device = word_embs.device

                # 取 HumanML 文本
                if isinstance(raw_text, (list, tuple)) and len(raw_text) > 0 and isinstance(raw_text[0], (list, tuple)):
                    text_list = [t[0] for t in raw_text]
                else:
                    text_list = list(raw_text)

                motions_full, out_lengths = edge_generate_from_text_via_render(
                    self.edge_model,
                    text_list,
                    start_index=yielded,
                    save_dir=self.save_dir,
                    render=self.render,
                )
                motions_22 = _take_first_22(motions_full).float()  # [B,T,22,3] 在 CPU

                motions_263 = batch_pose22xyz_to_feat263(motions_22)  # [B,T,263] CPU

                mean = torch.from_numpy(gt_dataset.mean).to(motions_263)
                std  = torch.from_numpy(gt_dataset.std).to(motions_263)
                motions_norm = (motions_263 - mean) / std

                motions_norm = motions_norm.to(device)
                out_lengths = out_lengths.to(device)

                yield (word_embs, pos_ohot, None, sent_lens, motions_norm, out_lengths, None)

                yielded += motions_22.shape[0]
                if self.num_samples_limit is not None and yielded >= self.num_samples_limit:
                    return

def get_edge_text_motion_loader(edge_model,
                                groundtruth_eval_loader,
                                num_samples_limit=None,
                                save_dir="test_text",
                                render=True,
                                mm_num_samples=None,
                                mm_num_times=None):
    """
    返回:
      motion_loader: 用于 Matching / FID / Diversity
      mm_motion_loader: 用于 MultiModality（同一文本多次采样）
    """
    # 普通评测 loader
    motion_loader = DataLoader(
        EdgeTextOnlyIterable(edge_model, groundtruth_eval_loader, num_samples_limit,
                             save_dir=save_dir, render=render),
        batch_size=None
    )

    # --------- MultiModality 专用 loader ---------
    if mm_num_samples is None or mm_num_times is None:
        mm_motion_loader = None
    else:
        # 用闭包方式实现一个简单的 iterator
        class EdgeMMLoader:
            def __iter__(self_inner):
                with torch.no_grad():
                    # 1) 先从 HumanML 的 gt_loader 里收集 mm_num_samples 个文本
                    text_bank = []
                    for batch in groundtruth_eval_loader:
                        _, _, raw_text, sent_lens, _, _, _ = batch
                        if isinstance(raw_text, (list, tuple)) and len(raw_text) > 0 and isinstance(raw_text[0], (list, tuple)):
                            t_list = [t[0] for t in raw_text]
                        else:
                            t_list = list(raw_text)
                        for t in t_list:
                            text_bank.append(t)
                            if len(text_bank) >= mm_num_samples:
                                break
                        if len(text_bank) >= mm_num_samples:
                            break

                    if len(text_bank) == 0:
                        return  # 直接空

                    B = len(text_bank)

                    # 2) 对同一批 text 重复采样 mm_num_times 次
                    from tempfile import TemporaryDirectory
                    with TemporaryDirectory(prefix="edge_mm_") as tmp_root:
                        rep_motion_list = []
                        for rep in range(mm_num_times):
                            rep_dir = os.path.join(tmp_root, f"rep_{rep}")
                            os.makedirs(rep_dir, exist_ok=True)
                            motions_full, out_lengths = edge_generate_from_text_via_render(
                                edge_model,
                                text_bank,
                                start_index=0,   # 每个 rep 在自己的子目录里，所以可以从 0 开始
                                save_dir=rep_dir,
                                render=False,    # multimodality 不需要 gif，可关掉可视化
                            )
                            motions_22 = _take_first_22(motions_full).float()     # [B,T,22,3]
                            motions_263 = batch_pose22xyz_to_feat263(motions_22)  # [B,T,263]

                            mean = torch.from_numpy(gt_dataset.mean).to(motions_263)
                            std  = torch.from_numpy(gt_dataset.std).to(motions_263)
                            motions_norm = (motions_263 - mean) / std             # [B,T,263]
                            rep_motion_list.append(motions_norm)

                        # rep_motion_list: list 长度 mm_num_times，每个 [B,T,263]
                        # 堆成 [B,mm_num_times,T,263] 再 reshape 为 [B*mm_num_times,T,263]
                        motions_stack = torch.stack(rep_motion_list, dim=1)  # [B,mm,T,263]
                        B2, mm, T_len, D = motions_stack.shape
                        assert mm == mm_num_times
                        motions_flat = motions_stack.view(B2 * mm, T_len, D)   # [B*mm,T,263]
                        m_lens_flat = torch.full((B2 * mm,), T_len, dtype=torch.long)

                        # 这里不搬 device，在 evaluate_multimodality 再搬
                        yield motions_flat, m_lens_flat

        mm_motion_loader = EdgeMMLoader()

    return motion_loader, mm_motion_loader

# ============ 五个评测项（Matching / FID / Diversity 不动） ============

def evaluate_matching_score(motion_loaders, file):
    match_score_dict = OrderedDict({})
    R_precision_dict = OrderedDict({})
    activation_dict = OrderedDict({})
    print('========== Evaluating Matching Score ==========')
    for motion_loader_name, motion_loader in motion_loaders.items():
        all_motion_embeddings, all_size = [], 0
        matching_score_sum, top_k_count = 0, 0
        with torch.no_grad():
            for idx, batch in enumerate(motion_loader):
                word_embeddings, pos_one_hots, _, sent_lens, motions, m_lens, _ = batch
                text_embeddings, motion_embeddings = eval_wrapper.get_co_embeddings(
                    word_embs=word_embeddings, pos_ohot=pos_one_hots,
                    cap_lens=sent_lens, motions=motions, m_lens=m_lens
                )
                dist_mat = euclidean_distance_matrix(text_embeddings.cpu().numpy(),
                                                     motion_embeddings.cpu().numpy())
                matching_score_sum += dist_mat.trace()
                argsmax = np.argsort(dist_mat, axis=1)
                top_k_mat = calculate_top_k(argsmax, top_k=3)
                top_k_count += top_k_mat.sum(axis=0)
                all_size += text_embeddings.shape[0]
                all_motion_embeddings.append(motion_embeddings.cpu().numpy())

            all_motion_embeddings = np.concatenate(all_motion_embeddings, axis=0)
            matching_score = matching_score_sum / all_size
            R_precision = top_k_count / all_size
            match_score_dict[motion_loader_name] = matching_score
            R_precision_dict[motion_loader_name] = R_precision
            activation_dict[motion_loader_name] = all_motion_embeddings

        print(f'---> [{motion_loader_name}] Matching Score: {matching_score:.4f}')
        print(f'---> [{motion_loader_name}] Matching Score: {matching_score:.4f}', file=file, flush=True)
        line = f'---> [{motion_loader_name}] R_precision: ' + ' '.join(
            [f'(top {i+1}): {R_precision[i]:.4f}' for i in range(len(R_precision))]
        )
        print(line); print(line, file=file, flush=True)
    return match_score_dict, R_precision_dict, activation_dict

def evaluate_fid(groundtruth_loader, activation_dict, file):
    eval_dict = OrderedDict({})
    gt_motion_embeddings = []
    print('========== Evaluating FID ==========')
    with torch.no_grad():
        for idx, batch in enumerate(groundtruth_loader):
            _, _, _, sent_lens, motions, m_lens, _ = batch
            motion_embeddings = eval_wrapper.get_motion_embeddings(motions=motions, m_lens=m_lens)
            gt_motion_embeddings.append(motion_embeddings.cpu().numpy())
    gt_motion_embeddings = np.concatenate(gt_motion_embeddings, axis=0)
    gt_mu, gt_cov = calculate_activation_statistics(gt_motion_embeddings)

    for model_name, motion_embeddings in activation_dict.items():
        mu, cov = calculate_activation_statistics(motion_embeddings)
        fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
        print(f'---> [{model_name}] FID: {fid:.4f}')
        print(f'---> [{model_name}] FID: {fid:.4f}', file=file, flush=True)
        eval_dict[model_name] = fid
    return eval_dict

def evaluate_diversity(activation_dict, file):
    eval_dict = OrderedDict({})
    print('========== Evaluating Diversity ==========')
    for model_name, motion_embeddings in activation_dict.items():
        diversity = calculate_diversity(motion_embeddings, diversity_times)
        eval_dict[model_name] = diversity
        print(f'---> [{model_name}] Diversity: {diversity:.4f}')
        print(f'---> [{model_name}] Diversity: {diversity:.4f}', file=file, flush=True)
    return eval_dict

# ============ 关键：真正计算 MultiModality（使用 mm_motion_loader）===========

def evaluate_multimodality(mm_motion_loaders, file):
    eval_dict = OrderedDict({})
    print('========== Evaluating MultiModality ==========')
    for model_name, mm_motion_loader in mm_motion_loaders.items():
        mm_motion_embeddings_list = []

        if mm_motion_loader is None:
            # 没有多模态 loader 的模型（目前基本不会出现），直接记 0
            multimodality = 0.0
        else:
            with torch.no_grad():
                for idx, batch in enumerate(mm_motion_loader):
                    # 我们在 EdgeMMLoader 里只 yield 一次：
                    #   motions: [N_total, T, 263]，N_total = num_captions * mm_num_times
                    #   m_lens : [N_total]
                    motions, m_lens = batch
                    motions = motions.to(wrapper_opt.device)
                    m_lens = m_lens.to(wrapper_opt.device)

                    motion_embeddings = eval_wrapper.get_motion_embeddings(
                        motions=motions, m_lens=m_lens
                    )   # [N_total, D]
                    mm_motion_embeddings_list.append(motion_embeddings.cpu())

            if len(mm_motion_embeddings_list) == 0:
                multimodality = 0.0
            else:
                # 拼成 [N_total, D]
                mm_motion_embeddings = torch.cat(mm_motion_embeddings_list, dim=0).numpy()
                assert mm_motion_embeddings.ndim == 2, \
                    f"Expect [N_total, D], got {mm_motion_embeddings.shape}"

                N_total, D = mm_motion_embeddings.shape

                # 这里的 N_total = num_captions * mm_num_times
                mm = mm_num_times
                if N_total < mm:
                    raise RuntimeError(
                        f"Not enough samples for multimodality: "
                        f"N_total={N_total}, mm_num_times={mm}"
                    )
                # 实际有效的 caption 数量
                num_captions = N_total // mm
                if N_total != num_captions * mm:
                    # 保险起见截断到整倍数
                    N_use = num_captions * mm
                    mm_motion_embeddings = mm_motion_embeddings[:N_use]
                    N_total = N_use

                # reshape 成 [num_captions, mm_num_times, D]，满足 calculate_multimodality 的要求
                mm_motion_embeddings = mm_motion_embeddings.reshape(num_captions, mm, D)

                # 现在 activation.shape 是 [N_text, mm_num_times, D]，assert 就不会再炸
                multimodality = calculate_multimodality(mm_motion_embeddings, mm)

        print(f'---> [{model_name}] Multimodality: {multimodality:.4f}')
        print(f'---> [{model_name}] Multimodality: {multimodality:.4f}', file=file, flush=True)
        eval_dict[model_name] = multimodality
    return eval_dict

# ============ 只返回五类指标均值的最小评测 ============

class _NullFile:
    def write(self, *args, **kwargs): pass
    def flush(self): pass

def evaluation_minimal():
    fnull = _NullFile()
    collected = OrderedDict({
        'Matching Score': OrderedDict(),
        'R_precision':    OrderedDict(),
        'FID':            OrderedDict(),
        'Diversity':      OrderedDict(),
        'MultiModality':  OrderedDict(),
    })

    for replication in range(replication_times):
        motion_loaders, mm_motion_loaders = {}, {}
        motion_loaders['ground truth'] = gt_loader

        for name, getter in eval_motion_loaders.items():
            motion_loader, mm_motion_loader = getter()
            motion_loaders[name] = motion_loader
            mm_motion_loaders[name] = mm_motion_loader

        mat_score_dict, R_precision_dict, acti_dict = evaluate_matching_score(motion_loaders, fnull)
        fid_score_dict = evaluate_fid(gt_loader, acti_dict, fnull)
        div_score_dict = evaluate_diversity(acti_dict, fnull)
        mm_score_dict  = evaluate_multimodality(mm_motion_loaders, fnull)

        for k, v in mat_score_dict.items():
            collected['Matching Score'].setdefault(k, []).append(v)
        for k, v in R_precision_dict.items():
            collected['R_precision'].setdefault(k, []).append(v)
        for k, v in fid_score_dict.items():
            collected['FID'].setdefault(k, []).append(v)
        for k, v in div_score_dict.items():
            collected['Diversity'].setdefault(k, []).append(v)
        for k, v in mm_score_dict.items():
            collected['MultiModality'].setdefault(k, []).append(v)

    results = OrderedDict({k: OrderedDict() for k in collected.keys()})
    for metric_name, model_dict in collected.items():
        for model_name, values in model_dict.items():
            arr = np.array(values)
            mean = arr.mean(axis=0)
            results[metric_name][model_name] = mean
    return results

# ============ 主入口 ============

if __name__ == '__main__':
    # 设备
    device_id = 0
    if torch.cuda.is_available():
        device = torch.device('cuda:%d' % device_id)
        torch.cuda.set_device(device_id)
    else:
        device = torch.device('cpu')

    # HumanML/T2M 数据配置
    dataset_opt_path = './checkpoints/t2m/Comp_v6_KLD005/opt.txt'

    # 评测超参
    mm_num_samples    = 100   # 用多少条 text 做 multimodality
    mm_num_repeats    = 30    # 保留原变量名，不在这版里用
    mm_num_times      = 2    # 每条 text 生成多少条 motion
    diversity_times   = 300
    replication_times = 1     # 调通后你可以再改回 20
    batch_size        = 32
    num_samples_limit = 1000

    # GT loader 和 evaluator
    gt_loader, gt_dataset = get_dataset_motion_loader(dataset_opt_path, batch_size, device)
    wrapper_opt = get_opt(dataset_opt_path, device)
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

    # EDGE 模型 & 音乐池
    opt = FineDance_parse_test_opt()
    opt.finetune = True   # 这里现在是 "纯舞蹈" 模式，和你 test(dance) 一致

    build_music_pool(opt)  # 先把音乐/genre 特征池构建好

    edge_model = EDGE(opt, opt.feature_type, opt.checkpoint)
    edge_model.eval()

    # 生成端 loader
    # 如果你只想跑数值评估，不要 GIF，把 render=True 改成 False 即可
    eval_motion_loaders = {
        'EDGE_text_only': lambda: get_edge_text_motion_loader(
            edge_model,
            gt_loader,
            num_samples_limit=num_samples_limit,
            save_dir="test_text",
            render=False,             # 不想要 gif 就改 False
            mm_num_samples=mm_num_samples,
            mm_num_times=mm_num_times,
        ),
    }

    # 跑评测
    results = evaluation_minimal()

    # 打印为 json
    import json as _json
    def _to_py(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        try:
            return float(v)
        except Exception:
            return v

    print(_json.dumps(
        {k: {m: _to_py(s) for m, s in d.items()} for k, d in results.items()},
        indent=2
    ))
