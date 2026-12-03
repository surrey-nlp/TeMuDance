# TeMuDance

[Project page and videos](https://xinranliu7715.github.io/temudance-page/) · [Paper](https://arxiv.org/abs/2604.17005)

TeMuDance generates 3D dance from music. Add a text prompt to guide the dancer’s actions.

<img src="figure/top.png" alt="TeMuDance overview" width="600">

## Pretrained checkpoints

Download the pretrained weights from Google Drive and place them in `checkpoints/`. Music-only generation needs **Music.pt**. Text-guided generation uses **all three**.

| Download | Role | Size |
| --- | --- | ---: |
| [Music.pt](https://drive.google.com/open?id=1J-pyrZtXQJeiSKpNtUxR4LzhQtchWDJ_) | Generates dance from music | 201.7 MiB |
| [Alignment.pt](https://drive.google.com/open?id=1yDYkl70v3JOwpFiyDruuWUt0-0gEFcj1) | Encodes motion, music and text in a shared space | 381.8 MiB |
| [Controlnet.pt](https://drive.google.com/open?id=1buAdiIj2Cn-2J9CGGLKJNHUfWwbzRxfW) | Guides the dance with the encoded action description | 152.5 MiB |

## Generate a dance

Use Python 3.9 and run these commands from the repository root. Trim your audio to the model’s clip length (120 frames at 30 fps) and save it as `clip.wav`. The first run downloads the pretrained audio and language encoders it needs.

```bash
python -m pip install -r temudance/requirements.txt
python -m temudance.preprocessing.music_wav --wav clip.wav --output prepared/clip.npz
```

Generate a dance from music alone, then use the same music and seed to ask the dancer to jump.

```bash
python -m temudance.generate --music-pool prepared/clip.npz \
  --seed 1234 --output outputs/music.npz

python -m temudance.generate --music-pool prepared/clip.npz \
  --text "A person jumps up high." \
  --seed 1234 --output outputs/jump.npz
```

The prompt applies to the whole clip by default. The examples run on CPU. Add `--device cuda` to either generation command to use a GPU. [Output format, joint positions and evaluation results](temudance/README.md)

## Data and preprocessing

FineDance provides paired music and dance. HumanML3D provides actions with text descriptions. We align their motion features and use a bidirectional Motion Bank to pair dance clips with action descriptions. These pairs train an eight-layer ControlNet on top of the frozen music backbone. [FineDance data](https://drive.google.com/file/d/1zQvWG9I0H4U3Zrm8d_QD_ehenZvqfQfS/view?usp=sharing) · [HumanML3D data](https://drive.google.com/drive/folders/1OZrTlAGRvLjXhXwnRiOC-oxYry1vf-Uu)

The HumanML3D preprocessing scripts recover **52 joints** from AMASS, export each clip and its mirror, and convert them into the 319 features used by TeMuDance. [52-joint conversion guide](temudance/preprocessing/README.md)

## Training

The original training pipeline has three stages. Configure the dataset paths for your installation before running them. [Training options](args.py)

```bash
# 1. Align motion, music and text
python train_seq.py --finetune --contrastive

# 2. Train the music-conditioned backbone
accelerate launch train_seq.py

# 3. Fine-tune the text-guided control branch
accelerate launch train_seq.py --finetune
```

## Citation

```bibtex
@article{liu2026temudance,
  title={TeMuDance: Contrastive Alignment-Based Textual Control for Music-Driven Dance Generation},
  author={Liu, Xinran and Kanojia, Diptesh and Wang, Wenwu and Feng, Zhenhua},
  journal={arXiv preprint arXiv:2604.17005},
  year={2026}
}
```
