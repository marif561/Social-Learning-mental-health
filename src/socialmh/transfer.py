"""Transfer learning (Section 4.3): fine-tune BERT-base-uncased, XLNet-base and RoBERTa-base.

The paper names the checkpoints but not the fine-tuning settings. The defaults below
(learning rate 2e-5, 3 epochs, batch 16, 256 tokens, best dev checkpoint by weighted F1)
are common choices and live in configs/transformer.yaml so they can be changed.
"""

from __future__ import annotations

from dataclasses import dataclass

CHECKPOINTS = {
    "BERT": "bert-base-uncased",
    "XLNet": "xlnet-base-cased",
    "RoBERTa": "roberta-base",
}


@dataclass
class FinetuneConfig:
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 16
    max_len: int = 256
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42


def finetune(model_name: str, train_texts, train_y, dev_texts, dev_y, n_labels: int, cfg: FinetuneConfig,
             output_dir: str):
    """Return (trainer, tokenizer). Raw text is used: the model's own tokenizer handles casing."""
    import numpy as np
    from datasets import Dataset
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(cfg.seed)
    ckpt = CHECKPOINTS.get(model_name, model_name)
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=n_labels)

    def encode(texts, labels):
        ds = Dataset.from_dict({"text": list(texts), "label": [int(y) for y in labels]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=cfg.max_len), batched=True,
                      remove_columns=["text"])

    def compute_metrics(pred):
        y_hat = np.argmax(pred.predictions, axis=-1)
        return {"accuracy": float((y_hat == pred.label_ids).mean()),
                "f1_weighted": f1_score(pred.label_ids, y_hat, average="weighted")}

    # Warmup as a step count: works on transformers 4.x and 5.x (5.x removed warmup_ratio).
    total_steps = -(-len(train_texts) // cfg.batch_size) * cfg.epochs
    args = TrainingArguments(
        output_dir=output_dir, learning_rate=cfg.lr, num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size * 2,
        weight_decay=cfg.weight_decay, warmup_steps=int(cfg.warmup_ratio * total_steps), eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="f1_weighted",
        save_total_limit=1, seed=cfg.seed, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=encode(train_texts, train_y),
                      eval_dataset=encode(dev_texts, dev_y), data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics)
    trainer.train()
    return trainer, tok


def predict(trainer, tok, texts, max_len: int = 256):
    import numpy as np
    from datasets import Dataset

    ds = Dataset.from_dict({"text": list(texts)}).map(
        lambda b: tok(b["text"], truncation=True, max_length=max_len), batched=True, remove_columns=["text"])
    return np.argmax(trainer.predict(ds).predictions, axis=-1)
