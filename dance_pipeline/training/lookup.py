"""Show the cross-dataset candidates and decision for one training window."""

import argparse
import json
from pathlib import Path

import torch

from .motion_bank import FORMAT, REVISION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument(
        "--id", required=True, help="A FineDance or HumanML3D sample_id from its training manifest"
    )
    args = p.parse_args()
    bank = torch.load(args.bank, map_location="cpu", weights_only=True, mmap=True)
    if (bank.get("format"), bank.get("revision")) != (FORMAT, REVISION):
        p.error("Expected a TeMuDance training motion bank")
    for query, gallery in (("fd", "hml"), ("hml", "fd")):
        ids = bank[query + "_names"]
        if args.id not in ids:
            continue
        idx = ids.index(args.id)
        table = bank["candidates"][query + "2" + gallery]
        candidates = []
        for rank, target in enumerate(table["index"][idx].tolist()):
            record = bank[gallery + "_records"][target]
            candidates.append(
                dict(
                    id=record["sample_id"],
                    source=record["source_id"],
                    frames=[record["start"], record["end"]],
                    captions=record.get("captions", []),
                    score=float(table["score"][idx, rank]),
                )
            )
        result = dict(
            query=args.id,
            captions=bank[query + "_records"][idx].get("captions", []),
            accepted=bool(table["accepted"][idx]),
            cycle_rank=int(table["cycle_rank"][idx]),
            margin=float(table["margin"][idx]),
            candidates=candidates,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    p.error(f"No window with ID {args.id!r} in this bank")


if __name__ == "__main__":
    main()
