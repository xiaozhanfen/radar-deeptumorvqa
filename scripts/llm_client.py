# -*- coding: utf-8 -*-
"""Generate answers using local vLLM or an OpenAI-compatible endpoint.

RADAR_LLM_BACKEND defaults to vllm. The optional openai backend uses
RADAR_LLM_BASE_URL, RADAR_LLM_API_KEY, and RADAR_LLM_MODEL.
"""
from __future__ import annotations

import os

_BACKEND = os.environ.get("RADAR_LLM_BACKEND", "vllm")
_vllm_llm = None  # Initialize the model lazily.


def _get_vllm(model_path: str):
    global _vllm_llm
    if _vllm_llm is None:
        from vllm import LLM
        # Override RADAR_LLM_GPU_UTIL to match the available memory.
        util = float(os.environ.get("RADAR_LLM_GPU_UTIL", "0.55"))
        max_len = int(os.environ.get("RADAR_LLM_MAX_LEN", "4096"))
        _vllm_llm = LLM(model=model_path, dtype="bfloat16",
                        gpu_memory_utilization=util, max_model_len=max_len)
    return _vllm_llm


def generate(system: str, user: str, max_tokens: int = 64,
             temperature: float = 0.0, model_path: str | None = None) -> str:
    """Generate a single answer and strip surrounding whitespace."""
    if _BACKEND == "openai":
        import openai
        client = openai.OpenAI(
            base_url=os.environ.get("RADAR_LLM_BASE_URL", "http://localhost:8877/v1"),
            api_key=os.environ.get("RADAR_LLM_API_KEY", "EMPTY"),
        )
        model = os.environ.get("RADAR_LLM_MODEL", model_path or "Qwen2.5-7B-Instruct")
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=temperature)
        return (r.choices[0].message.content or "").strip()

    # Generate locally with vLLM.
    model_path = model_path or os.environ.get("RADAR_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    llm = _get_vllm(model_path)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    from vllm import SamplingParams
    outs = llm.generate([prompt], SamplingParams(temperature=temperature, max_tokens=max_tokens))
    return outs[0].outputs[0].text.strip()


def generate_batch(system: str, users: list[str], max_tokens: int = 64,
                   temperature: float = 0.0, model_path: str | None = None) -> list[str]:
    """Use vLLM batching or one request per item for the API backend."""
    if _BACKEND == "openai":
        return [generate(system, u, max_tokens, temperature, model_path) for u in users]
    model_path = model_path or os.environ.get("RADAR_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    llm = _get_vllm(model_path)
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    tok = AutoTokenizer.from_pretrained(model_path)
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": u}],
        tokenize=False, add_generation_prompt=True) for u in users]
    outs = llm.generate(prompts, SamplingParams(temperature=temperature, max_tokens=max_tokens))
    return [o.outputs[0].text.strip() for o in outs]
