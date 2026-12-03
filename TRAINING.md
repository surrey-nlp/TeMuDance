# Training TeMuDance

Alignment and the music backbone can be trained independently. Build a Motion Bank with the alignment checkpoint, then train the eight-layer ControlNet with that bank and a frozen music backbone. The published `Alignment.pt` and `Music.pt` can be used directly for those last two steps.

## Prepare the data

Run from the repository root with the dependencies in `dance_pipeline/requirements.txt` and a compatible PyTorch3D installation. The commands below expect this layout. The FineDance feature arrays follow the native 30 fps timeline. Use the original HumanML3D split lists, captions, AMASS files and canonical joints. [HumanML3D conversion guide](dance_pipeline/preprocessing/README.md)

```text
data/
  train/motion_fea319/<track>.npy       # [frames, 319]
  train/wav2clip_fea/<track>.npy        # [frames, 512]
  Basic_music_fea/stft/<track>.npy      # [193, frames]
  finedance/dance_lable_data.json       # filename and style2 for each track
  HumanML3D/
    index.csv
    amass_data/<collection>/...
    texts/<clip>.txt
    HumanML3D/{train.txt,val.txt,test.txt,joints/}
```

```bash
DATA=data
SKELETON=assets/smplx/SMPLX_NEUTRAL.npz
FOLDS=prepared/training
GENRE=prepared/genre.npz
ALIGN=checkpoints/Alignment.pt
MUSIC=checkpoints/Music.pt

python -m dance_pipeline.training.prepare --dataset "$DATA" --smplx "$SKELETON" --output "$FOLDS"
python -m dance_pipeline.training.genre --labels "$DATA/finedance/dance_lable_data.json" --output "$GENRE"
```

Preparation restores HumanML3D at 30 fps, preserves caption intervals and keeps clips from the same AMASS recording in one split. FineDance uses the archived song-grouped training and validation splits. Bank windows span at most 120 frames. Alignment also uses longer annotated HumanML3D intervals. For the bank and trainers, `--skeleton` accepts the original neutral 55-joint rest array (`.npy`) as well as the neutral SMPL-X model.

## Train the alignment encoder

The published alignment run started from the original contrastive checkpoint at epoch 1150. It used two GPUs, a global batch of 32 pairs per domain, 6,000 updates and validation every 500 updates. If you have the historical initialization, replace `--fresh` with `--init /path/to/train-1150.pt`. The three public inference weights omit that earlier training artifact. The fresh option starts a new run with a pretrained DistilBERT text backbone.

```bash
torchrun --standalone --nproc-per-node=2 train_seq.py alignment \
  --data-dir "$FOLDS" --output runs/alignment --fresh
ALIGN=runs/alignment/best.pt
```

For one GPU, use `python train_seq.py alignment` with the same arguments. To resume, replace `--fresh` with `--resume runs/alignment/last.pt` and use the original world size and batch settings.

## Train or reuse the music backbone

Skip this command to use the downloaded `Music.pt`. To train the original music model, use the FineDance cross-genre split, its CLIP genre embeddings and the Adan optimizer. The generation checkpoint stores the exponential moving average at epoch 1300. The archived configuration does not specify the original random seed. Training again can yield different weights.

```bash
python train_seq.py music --dataset "$DATA" --genre "$GENRE" --skeleton "$SKELETON" \
  --output runs/music --epochs 1300 --batch-size 210
MUSIC=runs/music/epoch-1300.pt
```

## Build and query the Motion Bank

The bank encodes the actual motion in both datasets. It ranks clips using CSLS, motion-embedding cosine similarity and body-relative motion across seven phases. It filters ambiguous candidates using the score margin, minimum similarity and a reverse match to the same or an overlapping window. HumanML3D captions are attached after retrieval.

```bash
python -m model.build_pseudo_bank --data "$FOLDS" --alignment "$ALIGN" \
  --skeleton "$SKELETON" --output prepared/motion-bank.pt

python -m model.build_pseudo_bank lookup --bank prepared/motion-bank.pt --id fd:002:0:120
```

Use any `sample_id` in `train_fd.jsonl` or `train_hml.jsonl` to inspect its candidates, frame ranges and acceptance decision.

## Train ControlNet and generate

The trainer alternates between a dance window paired with a retrieved caption and a captioned motion paired with retrieved music. It optimizes only ControlNet. Use the same alignment checkpoint, training folds and skeleton that built the bank.

```bash
python train_seq.py control --data "$FOLDS" --alignment "$ALIGN" --music "$MUSIC" \
  --bank prepared/motion-bank.pt --genre "$GENRE" --skeleton "$SKELETON" \
  --output runs/control --steps 3000

python -m dance_pipeline.training.weights --alignment "$ALIGN" --music "$MUSIC" \
  --controlnet runs/control/best.pt --output checkpoints/retrained

python -m dance_pipeline.generate --trained --weights checkpoints/retrained \
  --music-pool prepared/clip.npz --text "A person jumps up high." \
  --output outputs/retrained-jump.npz
```

Use `--resume runs/control/last.pt` to resume ControlNet training. The music trainer resumes with `--resume` and the same output directory. Both trainers restore the optimizer and random state. The generation example takes the music features prepared in the quick start. [Prepare a music clip](README.md#generate-a-dance)
