"""Convert existing FineDance features and genre labels into a portable music pool."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from ..files import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='data')
    p.add_argument('--genre-json', default='data/finedance/dance_lable_data.json')
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--prefix', default='132', help='Select filenames with this prefix (default: 132).')
    selection.add_argument('--all-tracks', action='store_true', help='Use every track in test_all, without a prefix filter.')
    p.add_argument('--clip-model', default='openai/clip-vit-base-patch32')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--trust-pickle', action='store_true', help='Required for original local feature pickle files.')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not args.trust_pickle:
        p.error('Existing .pkl inputs require --trust-pickle.')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(args.threads)
    from transformers import AutoTokenizer, CLIPModel
    root = Path(args.data_root)
    prefix = '' if args.all_tracks else args.prefix
    files = list((root/'test_all/wav2clip_fea').glob(prefix+'*.pkl'))
    files.sort(key=lambda f: (''.join(str(f).split('_')[:-1]),int(f.stem.split('slice')[-1])))
    if not files:
        raise FileNotFoundError('No matching test_all/wav2clip_fea pickle files.')
    styles = {r['filename']:r['style2'] for r in json.loads(Path(args.genre_json).read_text())}
    model = CLIPModel.from_pretrained(args.clip_model).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.clip_model)
    cond, genres, sources = [], [], []
    genre_features = {}
    with torch.no_grad():
        for file in files:
            with file.open('rb') as f:
                wav = pickle.load(f)[0]
            basic_file = root/'test_all/Basic_music_fea/sftf'/file.with_suffix('.npy').name
            basic = np.load(basic_file, allow_pickle=False).T
            combined = np.concatenate((wav,basic),axis=-1)
            if len(combined)<120:
                combined = np.concatenate((combined,np.repeat(combined[-1:],120-len(combined),axis=0)))
            # Preserve original generation preprocessing: complex STFT is cast to its real part.
            combined = np.asarray(combined[:120].real,dtype=np.float32)
            if combined.shape!=(120,705) or not np.isfinite(combined).all():
                raise ValueError('Invalid music features: '+file.name)
            genre = styles.get(file.name.split('_')[0])
            text = f'This is a {genre} type of music.' if genre else 'This is a music.'
            if text not in genre_features:
                genre_features[text] = model.get_text_features(**tokenizer([text],padding=True,return_tensors='pt'))[0].cpu().numpy()
            genres.append(genre_features[text])
            cond.append(combined)
            sources.append({'name':file.name,'wav_sha256':file_sha256(file),'basic_sha256':file_sha256(basic_file)})
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,cond=np.stack(cond),cls=np.stack(genres),names=np.asarray([f.name for f in files]))
    tracks = sorted({f.name.split('_')[0] for f in files})
    output.with_suffix('.json').write_text(json.dumps({'clip_model':args.clip_model,'prefix':prefix,
        'all_tracks':args.all_tracks,'track_count':len(tracks),'tracks':tracks,'clip_count':len(files),
        'preprocessing':'Original generation protocol: real part of complex music features, no normalization.',
        'genre_labels_sha256':file_sha256(args.genre_json),'sources':sources},indent=2)+'\n')
    print(f'Saved {len(files)} music clips to {output}')


if __name__=='__main__':
    main()
