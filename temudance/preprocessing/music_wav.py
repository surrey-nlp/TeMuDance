"""Build one inference input from four seconds of audio and its music genre."""
import argparse
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", required=True, type=Path)
    p.add_argument("--genre", help="Music genre label (FineDance style2 for benchmark recordings)")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error(f"Output already exists: {args.output}")
    import librosa
    import wav2clip
    from transformers import AutoTokenizer, CLIPModel

    torch.set_num_threads(4)
    audio, _ = librosa.load(args.wav, sr=15360, res_type="kaiser_best")
    if len(audio) != 61440 or not np.isfinite(audio).all():
        p.error("Supply a four-second WAV clip")
    model = wav2clip.get_model(frame_length=512, hop_length=512).eval()
    vectors = wav2clip.embed_audio(audio, model)[0].T
    stft = librosa.stft(y=audio, n_fft=384, hop_length=512, pad_mode="constant")[:, :120]
    features = np.concatenate((vectors, stft.T.real), axis=1).astype(np.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.clip_model)
    clip = CLIPModel.from_pretrained(args.clip_model).eval()
    label = f"This is a {args.genre} type of music." if args.genre else "This is a music."
    genre = clip.get_text_features(**tokenizer([label], padding=True, return_tensors="pt")).cpu().numpy()
    if (features.shape != (120, 705) or genre.shape != (1, 512)
            or not np.isfinite(features).all() or not np.isfinite(genre).all()):
        raise ValueError("Invalid music features")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, cond=features[None], cls=genre, names=np.array([args.wav.name]))


if __name__ == "__main__":
    main()
