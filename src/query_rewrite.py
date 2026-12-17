"""PILOT-style Local Query Reformulation (Island D) + Sci-ZSEL Ontology-Filtered Synthetic Mentions.
Runs strictly locally on A10G using Qwen3-4B-Instruct-2507 (4-bit) — zero PHI ever leaves the server.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.preprocess import anchor_context

REWRITE_SYS = (
    "You are a clinical terminology assistant. Given a clinical mention and its surrounding note context, "
    "return a JSON object with exactly two keys:\n"
    '1. "std": the single best canonical standard clinical term (expanding abbreviations, brand->generic, lay->clinical, keeping laterality/stage).\n'
    '2. "hypernym": the immediate broader clinical category or parent concept.\n'
    "Output JSON only."
)


def parse_rewrite(text: str, fallback: str) -> tuple[str, str]:
    try:
        s = text[text.find("{") : text.rfind("}") + 1]
        d = json.loads(s)
        std = str(d.get("std") or fallback).strip()
        hyp = str(d.get("hypernym") or fallback).strip()
        return std, hyp
    except Exception:
        return fallback, fallback


def generate_rewrites(
    rows: list[dict],
    model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
    batch_size: int = 8,
    max_new_tokens: int = 64,
) -> list[tuple[str, str]]:
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, quantization_config=bnb, device_map={"": 0}).eval()

    prompts = []
    for r in rows:
        anchored, _ = anchor_context(r["mention"], r.get("context", ""), window=220)
        msg = [
            {"role": "system", "content": REWRITE_SYS},
            {"role": "user", "content": f"Mention: {r['mention']}\nContext: {anchored}"},
        ]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [("", "")] * len(rows)
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            enc = tok([prompts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            dec = [tok.decode(g[enc["input_ids"].shape[1] :], skip_special_tokens=True) for g in gen]
            for i, txt in zip(idx, dec):
                out[i] = parse_rewrite(txt, rows[i]["mention"])
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pools, encoding="utf-8")]
    rws = generate_rewrites(rows, model_name=args.model)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, (std, hyp) in zip(rows, rws):
            f.write(json.dumps({"id": r["id"], "std": std, "hypernym": hyp}) + "\n")
    print(f"Saved {len(rws)} rewrites -> {args.out}")


if __name__ == "__main__":
    main()
