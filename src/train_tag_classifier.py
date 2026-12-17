"""Context-aware SNOMED CT Semantic Tag / Top-Level Classifier.
Reduces wrong-semantic-tag SNOMED CT linking errors by predicting top semantic tags
from (section, mention, ±200-char context, optional entity type).
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.data_loaders import load_hackathon_rows
from src.ontology import OntologyDB
from src.preprocess import anchor_context_spans, clean_text, detect_section


class TagClassifier(nn.Module):
    def __init__(self, base_model: str, n_classes: int):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base_model)
        self.head = nn.Linear(self.enc.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(h)


def format_tag_input(mention: str, context: str, subconcept: str = "", section: str = "", include_section: bool = True) -> str:
    anchored, _, ms, _ = anchor_context_spans(mention, context, window=200)
    sec_val = (section or (detect_section(clean_text(context), ms) if context else "NONE")) if include_section else "NONE"
    sec = f"Section: {sec_val} | " if sec_val and sec_val != "NONE" else ""
    sc = f"Subconcept: {subconcept} | " if subconcept else ""
    return f"{sec}{sc}Mention: {mention} | Context: {anchored}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--base-model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir, db_dir, out_dir = Path(args.data_dir), Path(args.db_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ont = OntologyDB(db_dir / "snomed.sqlite", "SNOMEDCT_US")
    tr_raw = load_hackathon_rows(data_dir, "SNOMEDCT_US", "train")
    dv_raw = load_hackathon_rows(data_dir, "SNOMEDCT_US", "dev")

    def get_tag(code):
        c = ont.get_concept(code)
        return (c.get("semantic_tag") or "other") if c else "other"

    tag_counts = Counter(get_tag(r["gold"]) for r in tr_raw)
    # Keep tags with >= 10 train instances, group ultra-rare into "other"
    labels = sorted([t for t, cnt in tag_counts.items() if cnt >= 10 and t != "other"]) + ["other"]
    lbl2id = {t: i for i, t in enumerate(labels)}

    def make_examples(rows, drop_subconcept_prob=0.25):
        out = []
        for r in rows:
            t = get_tag(r["gold"])
            y = lbl2id.get(t, lbl2id["other"])
            sc = "" if random.random() < drop_subconcept_prob else r["subconcept"]
            out.append((format_tag_input(r["mention"], r["context"], sc), y))
        return out

    tr_ex = make_examples(tr_raw, drop_subconcept_prob=0.25)
    dv_ex = [(format_tag_input(r["mention"], r["context"], r["subconcept"]), lbl2id.get(get_tag(r["gold"]), lbl2id["other"])) for r in dv_raw]

    tok = AutoTokenizer.from_pretrained(args.base_model)
    clf = TagClassifier(args.base_model, len(labels)).cuda()
    opt = torch.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr_ex) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        clf.train()
        random.shuffle(tr_ex)
        for s in range(0, len(tr_ex), args.bs):
            b = tr_ex[s : s + args.bs]
            enc = tok([x[0] for x in b], padding=True, truncation=True, max_length=160, return_tensors="pt").to("cuda")
            ys = torch.tensor([x[1] for x in b], device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = clf(enc["input_ids"], enc["attention_mask"])
                loss = F.cross_entropy(logits.float(), ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        clf.eval()
        hits = 0
        with torch.no_grad():
            for s in range(0, len(dv_ex), 64):
                b = dv_ex[s : s + 64]
                enc = tok([x[0] for x in b], padding=True, truncation=True, max_length=160, return_tensors="pt").to("cuda")
                pred = clf(enc["input_ids"], enc["attention_mask"]).argmax(dim=-1).cpu().tolist()
                hits += sum(p == y for p, (_, y) in zip(pred, b))
        acc = hits / max(1, len(dv_ex))
        print(f"[TagClf Ep {ep}] DEV semantic-tag acc = {100*acc:.2f}%", flush=True)
        if acc > best_acc:
            best_acc = acc
            torch.save({"state": clf.state_dict(), "labels": labels, "base_model": args.base_model, "dev_acc": acc}, out_dir / "tag_clf.pt")
            (out_dir / "labels.json").write_text(json.dumps({"labels": labels, "dev_acc": acc}, indent=2))


if __name__ == "__main__":
    main()
