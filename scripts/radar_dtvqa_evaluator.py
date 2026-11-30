# -*- coding: utf-8 -*-
"""Adapt RADAR findings and a language model to the DeepTumorVQA evaluator.

Use deeptumorvqa-eval with --backend custom and
--custom-module radar_dtvqa_evaluator. The adapter loads cached findings by
scan ID and appends their evidence to the question prompt. The parser formats
a recognized multiple-choice answer as "The answer is X" for the v2 scorer.
Free-form answers pass through unchanged.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from deeptumorvqa.eval.vqa_evaluator import HFVLMEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_client  # noqa: E402

# ---------------------------------------------------------------------------
# Runtime configuration can be overridden with environment variables.
# ---------------------------------------------------------------------------
FINDINGS_DIR = Path(os.environ.get("RADAR_FINDINGS_DIR", "findings"))
LLM_MODEL = os.environ.get("RADAR_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MAX_NEW_TOKENS = int(os.environ.get("RADAR_LLM_MAX_NEW_TOKENS", "16"))   # Set a larger budget for free-form answers.
LLM_TEMPERATURE = float(os.environ.get("RADAR_LLM_TEMPERATURE", "0.0"))

_MC_ANSWER_RE = re.compile(r"^\s*(?:the\s+answer\s+is\s+)?\(?([A-D])\)?\s*[.:\s]?", re.IGNORECASE)


class RadarFindingsEvaluator(HFVLMEvaluator):
    """Direct VQA adapter for RADAR evidence and a language model."""

    def __init__(self, model_id: str = "RADAR+LLM", device: str = "cuda", **kwargs):
        super().__init__(model_id=model_id, device=device, **kwargs)
        self._index: dict[str, dict] = {}     # image_id -> findings record
        if FINDINGS_DIR.exists():
            for fp in FINDINGS_DIR.glob("*.json"):
                try:
                    rec = json.loads(fp.read_text())
                    self._index[rec["image_id"]] = rec
                except Exception:
                    continue
        print(f"[radar_evaluator] loaded findings for {len(self._index)} cases（{FINDINGS_DIR}）"
              f". LLM={LLM_MODEL} backend={llm_client._BACKEND}", flush=True)

    # ------------------------------------------------------------------
    # Recover the image ID from the NIfTI path supplied in 3d_volume mode.
    # ------------------------------------------------------------------
    @staticmethod
    def _image_id_from_video_path(video_path: str | None) -> str | None:
        if not video_path:
            return None
        p = Path(video_path)
        stem = p.name
        for suf in (".nii.gz", ".nii", ".gz"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        # In the released per-case layout, the scan ID is the parent directory.
        if stem in ("", "ct") and p.parent.name:
            return p.parent.name
        return stem or None

    def _evidence_for(self, video_path: str | None) -> str:
        image_id = self._image_id_from_video_path(video_path)
        if image_id is None:
            return ("[RADAR evidence unavailable: no CT path. Answer from general "
                    "radiology knowledge, and state your uncertainty.]")
        rec = self._index.get(image_id)
        if rec is None:
            return (f"[RADAR evidence unavailable for case {image_id}: not in cache "
                    f"({FINDINGS_DIR}). Answer from general radiology knowledge.]")
        if rec.get("notes"):
            return rec["evidence_text"] + "\n[notes] " + "; ".join(rec["notes"])
        return rec["evidence_text"]

    # ------------------------------------------------------------------
    # HFVLMEvaluator expects generate(prompt, images, video_path) -> str.
    # ------------------------------------------------------------------
    def generate(self, prompt: str, images: list | None = None,
                 video_path: str | None = None) -> str:
        evidence = self._evidence_for(video_path)
        # The evaluator supplies the question and answer-format instruction.
        user = (
            "You are answering a question about an abdominal CT case. "
            "Below is the structured evidence extracted from the case by the RADAR "
            "screening model (organ-level disease probabilities from image-text matching, "
            "plus organ volume / mean-HU measurements from its 3D segmentation).\n\n"
            f"<radar_evidence>\n{evidence}\n</radar_evidence>\n\n"
            "Question and instructions (follow the answer-format instruction exactly):\n"
            f"{prompt}"
        )
        raw = llm_client.generate(
            system=self.system_prompt, user=user,
            max_tokens=MAX_NEW_TOKENS, temperature=LLM_TEMPERATURE,
            model_path=LLM_MODEL,
        )
        return self._regularize(raw, prompt)

    # ------------------------------------------------------------------
    # Normalize the choice for the v2 answer extractor.
    # ------------------------------------------------------------------
    def _regularize(self, raw: str, prompt: str) -> str:
        if not raw:
            return raw
        m = _MC_ANSWER_RE.match(raw)
        if m and "single letter" in prompt:
            return f"The answer is {m.group(1).upper()}"
        return raw


# ---------------------------------------------------------------------------
# Factory used by the custom DeepTumorVQA backend.
# ---------------------------------------------------------------------------
def build_evaluator(args):
    # The evaluator handles benchmark options and the CLI label.
    return RadarFindingsEvaluator(model_id=os.environ.get("RADAR_LABEL", "RADAR+LLM"))
