# HumanML3D 52-joint preprocessing

The original exporter recovers the joint rotations from AMASS and writes one motion dictionary for each HumanML3D clip and its left/right mirror. The feature converter then writes the arrays read by the TeMuDance data loader.

## Inputs

Run the commands from the root of the TeMuDance repository. Set `HML` to your HumanML3D checkout. It should contain `index.csv` and the `human_body_prior` Python package used in its own preprocessing environment. The AMASS directory must retain the collection names used in the index. The body model directory holds `smplh/{male,female}/model.npz` and `dmpls/{male,female}/model.npz`. The feature conversion uses a separate neutral SMPL-X model. Obtain these inputs through their respective projects. [HumanML3D](https://github.com/EricGuo5513/HumanML3D) · [AMASS](https://amass.is.tue.mpg.de/) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
HML=data/HumanML3D
AMASS="$HML/amass_data"
MODELS="$HML/body_models"
SMPLX=assets/smplx/SMPLX_NEUTRAL.npz
```

## 1. Export the 52-joint clips

```bash
PYTHONPATH="$HML${PYTHONPATH:+:$PYTHONPATH}" python -m dance_pipeline.preprocessing.raw_pose_processing \
  --humanml-root "$HML" --amass "$AMASS" --body-models "$MODELS" \
  --output prepared/HumanML3D_52/joints
```

The exporter applies the original HumanML3D index and the collection trims from our archived 52-joint script. Each `<id>.npy` is a dictionary with global joint positions `full_pose [T,52,3]`, axis-angle `poses [T,156]` and translations `trans [T,3]`. `M<id>.npy` is its mirrored counterpart. `conversion.json` lists missing recordings and excluded IDs. Add `--id 000000` for a one-clip check. The optional `--trust-pose-cache` reuses existing local pose dictionaries under `$HML/pose_data`.

## 2. Convert to model inputs

```bash
python -m dance_pipeline.preprocessing.motion_representation_319 \
  --src_dir prepared/HumanML3D_52/joints --smplx_path "$SMPLX" \
  --out_dir "$HML/motion319"
```

The converter reads the trusted dictionaries produced in step 1. It writes each clip and its mirror as a float32 `[T,319]` array at 30 fps. Columns 0–3 are foot contacts, columns 4–6 are root translation, and the remaining 312 values are 6D local rotations. The 52 rotations follow SMPL-H order, with 22 body joints, 15 left-hand joints and 15 right-hand joints. The original captions and split IDs remain usable. Run with `--check 2` to compare forward kinematics with SMPL-X on two clips. Use a fresh output directory for each conversion.

## Source frame rate for alignment training

The alignment preprocessing script recovers elapsed time from the individual AMASS capture rate and the original sampling stride. For recordings where the effective rate differs from 20 fps, this changes the frame count and the placement of timed captions. To reproduce the alignment training inputs directly from AMASS, use this command with the original HumanML3D joints for its length checks.

```bash
python -m dance_pipeline.preprocessing.humanml \
  --index "$HML/index.csv" --amass "$AMASS" --smplx "$SMPLX" \
  --canonical-joints "$HML/HumanML3D/joints" --output prepared/alignment/hml_motion
```

Point `--canonical-joints` to the indexed joint files in your HumanML3D installation. The conversion report includes the raw capture rate, source stride and caption-seconds-to-frames scale for each exported clip. This path applies the collection trims and end-index convention used for alignment training. Use the first two steps when reproducing the archived 52-joint files.

The index convention and parts of the conversion follow the HumanML3D project. [HumanML3D license](LICENSE-HumanML3D)
