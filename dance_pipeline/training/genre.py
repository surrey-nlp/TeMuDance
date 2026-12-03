"""Cache all CLIP genre vectors once, outside Dataset workers."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, CLIPModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(out)
    rows = json.loads(Path(a.labels).read_text())
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=False)
    model = CLIPModel.from_pretrained(a.model, local_files_only=False).eval()
    ids, features = [], []
    with torch.no_grad():
        for r in rows:
            inputs = tokenizer(
                [f"This is a {r['style2']} type of music."], padding=True, return_tensors="pt"
            )
            features.append(model.get_text_features(**inputs)[0].numpy())
            ids.append(str(r["filename"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.asarray(ids), features=np.stack(features))
    print(json.dumps({"tracks": len(ids), "output": str(out)}))


if __name__ == "__main__":
    main()
