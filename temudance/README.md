# TeMuDance inference

The repository README includes the Google Drive downloads and a complete example using a four-second WAV. [Checkpoints](../README.md#pretrained-checkpoints) · [Quick start](../README.md#generate-a-dance)

## Weights and outputs

The loader reads `Music.pt`, `Alignment.pt` and `Controlnet.pt` from `checkpoints/` and verifies each required file's SHA-256 digest. Use `--weights DIRECTORY` for a different location. To run text control offline, pass `--text-model PATH` with a local copy of the DistilBERT model and tokenizer. [Checkpoint manifest](release.json)

Text prompts apply to the full clip by default. For a shorter interval, pass both `--start` and `--end` as zero-based frame indices. The end frame is exclusive.

Each generated NPZ file contains a float32 `motion` array of shape `[120, 319]` and JSON metadata with the music clip, seed and sampling settings. To also save 3D joint positions in `joints [120, 55, 3]`, install a PyTorch3D build compatible with your PyTorch version and pass `--smplx assets/smplx/SMPLX_NEUTRAL.npz`. [SMPL-X model](https://smpl-x.is.tue.mpg.de/)

## FineDance music inputs

If you already have the FineDance test features, build a pool from `test_all/wav2clip_fea/*.pkl`, `test_all/Basic_music_fea/sftf/*.npy` and the genre labels. Run from the repository root and use trusted local pickle files.

```bash
python -m temudance.preprocessing.music_pool --data-root data \
  --genre-json data/FineDance/dance_lable_data.json --all-tracks \
  --trust-pickle --output prepared/music_test_all.npz
```

Select a clip with `--music-pool prepared/music_test_all.npz --index N` when generating.

## Music-only evaluation

We evaluated the frozen music backbone on 270 four-second clips from 18 FineDance test recordings. Each clip was generated once with music guidance 2.7 and 50 DDIM steps at eta 1. The text-guided example uses music guidance 1 and eta 0. [Full results and sampling settings](music_benchmark.json)

| Body FID-k ↓ | Hand FID-k ↓ | Body Div-k | Hand Div-k | BA ↑ | PFC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 23.53 | 17.51 | 6.05 | 8.56 | 0.2206 | 0.2106 |
