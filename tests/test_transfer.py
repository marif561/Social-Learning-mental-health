"""Run the fine-tuning code end to end with a tiny, randomly initialised BERT built locally.

No download is needed, so this checks the Trainer wiring (tokenisation, metrics, best-checkpoint
selection, prediction) in CI.
"""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from socialmh.data import LABELS, load_dataset, texts  # noqa: E402
from socialmh.transfer import FinetuneConfig, finetune, predict  # noqa: E402

from pathlib import Path  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def tiny_bert(path: Path, corpus: list[str]) -> str:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    words = sorted({w for t in corpus for w in t.lower().split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64, num_labels=len(LABELS))
    BertForSequenceClassification(cfg).save_pretrained(path)
    return str(path)


def test_finetune_and_predict(tmp_path):
    train, dev, test = load_dataset(SAMPLE)
    raw_tr, raw_dev, raw_te = (texts(d, clean=False) for d in (train, dev, test))
    (tmp_path / "tiny").mkdir()
    model_dir = tiny_bert(tmp_path / "tiny", [*raw_tr, *raw_dev, *raw_te])
    cfg = FinetuneConfig(epochs=1, batch_size=4, max_len=32)
    trainer, tok = finetune(model_dir, raw_tr, train["label_id"], raw_dev, dev["label_id"], len(LABELS), cfg,
                            str(tmp_path / "out"))
    pred = predict(trainer, tok, raw_te, cfg.max_len)
    assert pred.shape == (len(test),)
    assert set(pred.tolist()) <= set(range(len(LABELS)))
