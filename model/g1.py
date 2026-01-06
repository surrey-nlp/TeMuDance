import os, json
from graph_cache import build_hsg_from_sentence  # 直接复用你单句的函数

INPUT_DIR = "/mnt/fast/nobackup/scratch4weeks/xl01315/dataset/HumanML3D/texts"
OUTPUT_DIR = "/mnt/fast/nobackup/scratch4weeks/xd00101/xl01/Version_II/cache_dir/graphs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for fname in sorted(os.listdir(INPUT_DIR)):
    if not fname.endswith(".txt"):
        continue
    in_path = os.path.join(INPUT_DIR, fname)
    out_path = os.path.join(OUTPUT_DIR, fname.replace(".txt", ".hsg.json"))

    with open(in_path, "r", encoding="utf-8") as f:
        line = f.readline().strip()  # 只取第一行
    if not line:
        continue
    parts = line.split("#")
    if len(parts) < 2:
        continue

    sentence = parts[0].strip()
    pos_seq = parts[1].strip()

    g = build_hsg_from_sentence(sentence, pos_seq)
    obj = {
        "nodes": [n.__dict__ for n in g.nodes],
        "edges": [e.__dict__ for e in g.edges],
        "meta": g.meta
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print("[OK]", fname, "->", out_path)