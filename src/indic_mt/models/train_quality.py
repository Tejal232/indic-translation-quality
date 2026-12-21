"""QE head training entrypoint (run on Kaggle, week 4).

Labels file (data/derived/qe_train.jsonl), one JSON object per line:
  {"source": str, "hypothesis": str, "needs_edit": 0|1,
   "error_word_spans": [[start_tok, end_tok], ...]}
First from COMET-percentile pseudo-labels (+XCOMET span hypotheses), then the
human gold set is appended with weight 1.0 vs pseudo-label weight 0.3.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_labels(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def bio_tags_for_words(n_words: int, spans: list[list[int]]) -> list[int]:
    """0=O, 1=B-ERR, 2=I-ERR over whitespace words (subword projection is inverted at train time)."""
    tags = [0] * n_words
    for start, end in spans:
        for i in range(min(start, n_words), min(end, n_words)):
            tags[i] = 1 if i == start else 2
    return tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/derived/qe_train.jsonl")
    ap.add_argument("--encoder-id", default="google/muril-base-cased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default="checkpoints/qe_head.pt")
    args = ap.parse_args()

    import importlib.util

    if importlib.util.find_spec("torch") is None:
        raise SystemExit("torch required — run on Kaggle per README compute plan")
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer

    class _Heads(torch.nn.Module):
        def __init__(self, encoder: torch.nn.Module, hidden: int) -> None:
            super().__init__()
            self.encoder = encoder
            self.sentence = torch.nn.Linear(hidden, 2)
            self.tokens = torch.nn.Linear(hidden, 3)

        def forward(self, input_ids, attention_mask, word_mask):  # type: ignore[no-untyped-def]
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            return self.sentence(out.pooler_output), self.tokens(out.last_hidden_state)

    class QEDataset(Dataset):
        def __init__(self, rows: list[dict], tok) -> None:
            self.rows, self.tok = rows, tok

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> dict:
            r = self.rows[i]
            words = r["hypothesis"].split()
            enc = self.tok(
                r["source"],
                r["hypothesis"],
                truncation=True,
                max_length=args.max_len,
                padding="max_length",
                is_split_into_words=False,
                return_tensors="pt",
            )
            labels = torch.tensor(bio_tags_for_words(len(words), r.get("error_word_spans", [])))
            return {
                "input_ids": enc["input_ids"][0],
                "attention_mask": enc["attention_mask"][0],
                "y_sent": torch.tensor(int(r["needs_edit"])),
                "y_tok": labels,
                "n_words": torch.tensor(len(words)),
            }

    tok = AutoTokenizer.from_pretrained(args.encoder_id)
    encoder = AutoModel.from_pretrained(args.encoder_id)
    model = _Heads(encoder, encoder.config.hidden_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    if device == "cuda":
        model.encoder.half()

    ds = QEDataset(load_labels(Path(args.labels)), tok)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    steps_per_epoch = max(1, math.ceil(len(ds) / args.batch_size))
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_steps=steps_per_epoch * args.epochs
    )

    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits_sent, logits_tok = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                word_mask=batch["n_words"],
            )
            loss_sent = torch.nn.functional.cross_entropy(logits_sent, batch["y_sent"])
            n_words_max = int(batch["n_words"].max().item())
            loss_tok = torch.nn.functional.cross_entropy(
                logits_tok[:, :n_words_max].permute(0, 2, 1),
                torch.nn.functional.pad(batch["y_tok"], (0, max(0, n_words_max - batch["y_tok"].shape[1]))),
            )
            loss = loss_sent + 0.5 * loss_tok
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        print(f"epoch {epoch}: loss {running / steps_per_epoch:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "tokenizer": tok}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
