#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a scan manifest from a local DeepTumorVQA 2.0 release.

The benchmark requires benchmark/test_qa.json. To build a train manifest, pass
--split train and supply the released train question CSV via --train_csv if it
differs from train/train_qa.csv. The optional --train_limit caps unique scans.
The output is JSONL with image_id and nii_path fields.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def find_nii(root: Path, image_id: str) -> str | None:
    """Find a scan in the released per-case layout or a flat CT directory.
    """
    candidates = [
        root / "benchmark" / "ct" / image_id / "ct.nii.gz",
        root / "train" / "ct" / image_id / "ct.nii.gz",
        root / "benchmark" / "ct" / f"{image_id}.nii.gz",
        root / "ct" / f"{image_id}.nii.gz",
        root / "benchmark" / "ct" / f"{image_id}.nii",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for pattern in (f"{image_id}.nii.gz", f"ct/{image_id}/ct.nii.gz"):
        hits = sorted(root.rglob(pattern))
        if hits:
            return str(hits[0])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="benchmark", choices=["benchmark", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_csv", default="train/train_qa.csv")
    ap.add_argument("--train_limit", type=int, default=None,
                    help="Limit the training manifest to the first N unique CT scans.")
    args = ap.parse_args()

    root = Path(args.data_dir)
    if args.split == "benchmark":
        qa_path = root / "benchmark" / "test_qa.json"
        qa = json.loads(qa_path.read_text())
        if isinstance(qa, dict):              # Also accept a top-level questions wrapper.
            qa = qa.get("questions", qa.get("data", list(qa.values())))
        image_ids = sorted({q["image_id"] for q in qa})
    else:
        with open(root / args.train_csv) as f:
            rows = list(csv.DictReader(f))
        image_ids = sorted({r["image_id"] for r in rows})
        if args.train_limit:
            image_ids = image_ids[: args.train_limit]

    n_missing = 0
    with open(args.out, "w") as f:
        for iid in image_ids:
            p = find_nii(root, iid)
            if p is None:
                n_missing += 1
                continue
            f.write(json.dumps({"image_id": iid, "nii_path": p}) + "\n")
    print(f"[build_manifest] split={args.split} unique_ct={len(image_ids)} "
          f"missing_ct={n_missing} -> {args.out}")


if __name__ == "__main__":
    main()
