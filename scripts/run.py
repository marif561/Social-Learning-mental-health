"""Train and evaluate one family of models on the test split.

    python scripts/run.py --family ml                       # LinearSVC, LR, NB, RF
    python scripts/run.py --family dl --models Bi-LSTM      # one deep model
    python scripts/run.py --family tl --models RoBERTa      # fine-tune RoBERTa (GPU advised)
    python scripts/run.py --family ml --data data/sample    # quick check on invented posts

Results go to results/<family>.csv, with per-class reports and confusion matrices in
results/details/.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from socialmh.data import LABELS, load_dataset, texts
from socialmh.metrics import confusion, per_class, scores

ROOT = Path(__file__).resolve().parents[1]


def save(results, details, out: Path, family: str):
    (out / "details").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / f"{family}.csv", index=False)
    for name, (report, cm) in details.items():
        stem = name.replace("/", "_")
        (out / "details" / f"{stem}_per_class.json").write_text(json.dumps(report, indent=2))
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / "details" / f"{stem}_confusion.csv")
    print(pd.DataFrame(results).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["ml", "dl", "tl"], required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--data", default="data/reddit")
    ap.add_argument("--field", default="post", choices=["post", "title", "both"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train, dev, test = load_dataset(args.data)
    out = Path(args.out)
    results, details = [], {}

    def record(name, y_pred):
        s = scores(test["label_id"], y_pred)
        results.append({"family": args.family, "model": name, **s})
        details[name] = (per_class(test["label_id"], y_pred), confusion(test["label_id"], y_pred))

    if args.family == "ml":
        from socialmh.classical import CLASSIFIERS, make_pipeline
        cfg = yaml.safe_load((ROOT / "configs" / "classical.yaml").read_text())
        x_tr, x_te = texts(train, args.field), texts(test, args.field)
        for name in args.models or list(CLASSIFIERS):
            pipe = make_pipeline(name, tuple(cfg["ngram_range"]), cfg["max_features"], args.seed)
            record(name, pipe.fit(x_tr, train["label_id"]).predict(x_te))

    elif args.family == "dl":
        import torch
        from socialmh.deep import MODELS, TrainConfig, Vocab, build, predict, train as fit
        cfg = yaml.safe_load((ROOT / "configs" / "deep.yaml").read_text())
        tc = TrainConfig(cfg["epochs"], cfg["batch_size"], cfg["lr"], cfg["max_len"], args.seed)
        x_tr, x_dev, x_te = (texts(d, args.field) for d in (train, dev, test))
        vocab = Vocab(x_tr, cfg["vocab_size"], cfg["min_freq"])
        X_tr, X_dev, X_te = (vocab.encode(x, tc.max_len) for x in (x_tr, x_dev, x_te))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for name in args.models or list(MODELS):
            torch.manual_seed(args.seed)
            model = build(name, len(vocab), len(LABELS), emb_dim=cfg["emb_dim"], hidden=cfg["hidden"],
                          layers=cfg["layers"], dropout=cfg["dropout"])
            print(f"== {name}")
            model = fit(model, X_tr, train["label_id"].values, X_dev, dev["label_id"].values, tc, device)
            record(name, predict(model, X_te, device=device).numpy())

    else:
        from socialmh.transfer import CHECKPOINTS, FinetuneConfig, finetune, predict
        cfg = FinetuneConfig(**yaml.safe_load((ROOT / "configs" / "transformer.yaml").read_text()), )
        cfg.seed = args.seed
        raw = {s: texts(d, args.field, clean=False) for s, d in (("train", train), ("dev", dev), ("test", test))}
        for name in args.models or list(CHECKPOINTS):
            trainer, tok = finetune(name, raw["train"], train["label_id"], raw["dev"], dev["label_id"],
                                    len(LABELS), cfg, str(out / "checkpoints" / name))
            record(name, predict(trainer, tok, raw["test"], cfg.max_len))

    save(results, details, out, args.family)


if __name__ == "__main__":
    main()
