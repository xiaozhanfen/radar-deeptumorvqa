#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert RADAR probability caches into structured findings for the reader.

A score at or above tau is marked positive. Scores between tau_lo and tau are
marked possible. The evidence also includes available segmentation-derived
organ volumes and mean HU values. Keeping this step separate allows threshold
or formatting changes without rerunning volumetric inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_findings(rec: dict, tau: float, tau_lo: float, topk: int):
    probs = rec.get("probs", {})
    items = [(k, v) for k, v in probs.items() if v == v]  # Exclude NaN scores from incomplete organs.
    items.sort(key=lambda x: -x[1])

    findings = []
    for name, p in items:
        if p >= tau:
            level = "positive"
        elif p >= tau_lo:
            level = "possible"
        else:
            continue
        organ = name.split("_")[0]
        findings.append({"organ_zh": organ, "task": name, "prob": round(p, 4), "level": level})

    return {"image_id": rec["image_id"],
            "radar_task_set": rec.get("radar_task_set"),
            "findings": findings[:topk],
            "n_positive": sum(1 for f in findings if f["level"] == "positive"),
            "n_possible": sum(1 for f in findings if f["level"] == "possible"),
            "organ_stats": rec.get("organ_stats", {}),
            "notes": rec.get("notes", [])}


def render_text(f: dict) -> str:
    """Render and store the text evidence passed to the reader."""
    lines = []
    pos = [x for x in f["findings"] if x["level"] == "positive"]
    poss = [x for x in f["findings"] if x["level"] == "possible"]
    if pos:
        lines.append("Definite findings: " + "; ".join(
            f"{x['task']} (p={x['prob']:.2f})" for x in pos))
    if poss:
        lines.append("Possible findings (lower confidence): " + "; ".join(
            f"{x['task']} (p={x['prob']:.2f})" for x in poss))
    if not lines:
        lines.append("No significant positive findings on the RADAR disease screen.")
    stats = f.get("organ_stats") or {}
    if stats:
        ms = []
        for name, s in stats.items():
            v = s.get("volume_mm3")
            hu = s.get("mean_hu")
            if v is not None and hu is not None:
                ms.append(f"{name}: volume={v/1000:.0f} cm^3, mean HU={hu:.0f}")
            elif v is not None:
                ms.append(f"{name}: volume={v/1000:.0f} cm^3")
        if ms:
            lines.append("Organ measurements (from segmentation): " + "; ".join(ms))
    if f.get("notes"):
        lines.append("Notes: " + "; ".join(f["notes"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=0.5, help="Positive finding threshold.")
    ap.add_argument("--tau_lo", type=float, default=0.3, help="Lower bound for possible findings.")
    ap.add_argument("--topk", type=int, default=8)
    args = ap.parse_args()

    cache_dir, out_dir = Path(args.cache), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(cache_dir.glob("*.json"))
    n_skip = 0
    for fp in files:
        rec = json.loads(fp.read_text())
        if rec.get("skipped"):
            n_skip += 1
        f = build_findings(rec, args.tau, args.tau_lo, args.topk)
        f["evidence_text"] = render_text(f)
        (out_dir / fp.name).write_text(json.dumps(f, ensure_ascii=False, indent=1))
    print(f"[cache_to_findings] {len(files)} cases -> {out_dir} (skipped cases: {n_skip}, "
          f"tau={args.tau}, tau_lo={args.tau_lo}, topk={args.topk})")


if __name__ == "__main__":
    main()
