# TeMuDance

[Project page and videos](https://xinranliu7715.github.io/temudance-page/) · [Paper (ACM MM 2026)](https://doi.org/10.1145/3767308.3835954)

TeMuDance generates 3D dance from music. Add a text prompt to guide the dancer’s actions.

<img src="figure/top.png" alt="TeMuDance overview" width="600">

## Pretrained checkpoints

Place the weights in `checkpoints/`. Download the music backbone for music-only generation. For text control, download all three.

- Music-conditioned dance backbone · [Music.pt](https://drive.google.com/open?id=1J-pyrZtXQJeiSKpNtUxR4LzhQtchWDJ_)
- Motion, music and text encoders · [Alignment.pt](https://drive.google.com/open?id=1yDYkl70v3JOwpFiyDruuWUt0-0gEFcj1)
- Text-guided ControlNet · [Controlnet.pt](https://drive.google.com/open?id=1buAdiIj2Cn-2J9CGGLKJNHUfWwbzRxfW)

## Generate a dance

The `dance_pipeline/` package contains the training, Motion Bank retrieval and generation code. The music backbone generates dance from audio, and ControlNet adds text guidance. [Music backbone](dance_pipeline/networks/music_backbone.py) · [ControlNet](dance_pipeline/networks/control.py)

Run the commands below from the repository root with Python 3.9. Save a four-second audio clip as `clip.wav` (120 motion frames at 30 fps). The first run downloads the pretrained encoders it needs.

```bash
python -m pip install -r dance_pipeline/requirements.txt
python -m dance_pipeline.preprocessing.music_wav --wav clip.wav --output prepared/clip.npz
```

Generate a dance from music alone, then guide the dancer to jump using the same music.

```bash
python -m dance_pipeline.generate --music-pool prepared/clip.npz --output outputs/music.npz

python -m dance_pipeline.generate --music-pool prepared/clip.npz \
  --text "A person jumps up high." --output outputs/jump.npz
```

The prompt applies to the whole clip by default. To guide part of the dance, pass `--start` and `--end` as zero-based frame indices (end exclusive). Add `--device cuda` to run on a GPU.

Each output NPZ contains a `motion` array of shape `[120, 319]` and the generation settings. To include 3D joint positions, install PyTorch3D and pass `--smplx assets/smplx/SMPLX_NEUTRAL.npz`. [SMPL-X model](https://smpl-x.is.tue.mpg.de/)

## Data and preprocessing

FineDance provides paired music and dance. HumanML3D provides actions with text descriptions. We align their motion features and use a bidirectional Motion Bank to pair dance clips with action descriptions. These pairs train an eight-layer ControlNet on top of the frozen music backbone. [FineDance data](https://drive.google.com/file/d/1zQvWG9I0H4U3Zrm8d_QD_ehenZvqfQfS/view?usp=sharing) · [HumanML3D data](https://drive.google.com/drive/folders/1OZrTlAGRvLjXhXwnRiOC-oxYry1vf-Uu)

If you already have the FineDance music features, run `python -m dance_pipeline.preprocessing.music_pool --help` for the inputs needed to build a music pool. Select a clip from the pool with `--index` during generation.

The HumanML3D preprocessing scripts recover **52 joints** from AMASS, export each clip and its mirror, and convert them into the 319 features used by TeMuDance. [52-joint conversion guide](dance_pipeline/preprocessing/README.md)

## Training

Train the alignment encoder and the music backbone independently. The Motion Bank uses the alignment encoder to match FineDance and HumanML3D windows in both directions. ControlNet learns from the accepted pairs while the music backbone stays frozen. Generation uses the trained ControlNet directly. [Training commands and data layout](TRAINING.md)

## Citation

```bibtex
@inproceedings{liu2026temudance,
  title={{TeMuDance}: Contrastive Alignment-Based Textual Control for Music-Driven Dance Generation},
  author={Liu, Xinran and Kanojia, Diptesh and Wang, Wenwu and Feng, Zhenhua},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  year={2026},
  pages={6718--6727},
  publisher={Association for Computing Machinery},
  doi={10.1145/3767308.3835954}
}
```
