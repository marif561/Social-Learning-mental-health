import csv
import subprocess
import sys
from pathlib import Path

import pytest

from socialmh.analysis import mention_matrix, words_per_post
from socialmh.classical import CLASSIFIERS, make_pipeline
from socialmh.data import LABELS, load_dataset, normalise_label, preprocess, texts
from socialmh.metrics import per_class, scores

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


# --- data -----------------------------------------------------------------------------
def test_preprocess_matches_section_3_2():
    out = preprocess("I'm SOOOOO tired!!! Can't sleep... at all")
    assert out == out.lower()
    assert "!" not in out and "." not in out
    assert "soo" in out.split() and "sooooo" not in out
    assert "at" not in out.split() and "all" not in out.split()        # stop words removed


def test_labels():
    assert normalise_label("ADHA") == "adhd"          # spelling used in the paper's tables
    assert normalise_label(" PTSD ") == "ptsd"
    with pytest.raises(ValueError):
        normalise_label("schizophrenia")


def test_sample_dataset_loads_all_classes():
    train, dev, test = load_dataset(SAMPLE)
    assert set(train["label"]) == set(LABELS)
    assert len(texts(train, "both")) == len(train)


# --- models -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CLASSIFIERS))
def test_classical_pipelines_fit_and_predict(name):
    train, _, test = load_dataset(SAMPLE)
    pipe = make_pipeline(name, max_features=1000)
    pred = pipe.fit(texts(train), train["label_id"]).predict(texts(test))
    assert len(pred) == len(test)
    assert pipe.named_steps["tfidf"].ngram_range == (1, 3)
    s = scores(test["label_id"], pred)
    assert 0 <= s["accuracy"] <= 1 and set(s) == {"accuracy", "f1_weighted", "f1_macro"}


def test_deep_models_shapes_and_training():
    torch = pytest.importorskip("torch")
    from socialmh.deep import MODELS, TrainConfig, Vocab, build, predict, train

    train_df, dev_df, _ = load_dataset(SAMPLE)
    x = texts(train_df)
    vocab = Vocab(x, min_freq=1)
    X = vocab.encode(x, max_len=32)
    for name in MODELS:
        model = build(name, len(vocab), len(LABELS), emb_dim=16, hidden=8, layers=3)
        assert model(X).shape == (len(x), len(LABELS))
    model = build("Bi-LSTM", len(vocab), len(LABELS), emb_dim=16, hidden=8)
    Xd = vocab.encode(texts(dev_df), 32)
    model = train(model, X, train_df["label_id"].values, Xd, dev_df["label_id"].values,
                  TrainConfig(epochs=2, batch_size=4, max_len=32), log=lambda *_: None)
    assert predict(model, Xd).shape == (len(dev_df),)


def test_cnn_ignores_padding():
    torch = pytest.importorskip("torch")
    from socialmh.deep import build

    torch.manual_seed(0)
    model = build("CNN", 20, 6, emb_dim=8, hidden=8).eval()
    short = torch.tensor([[5, 6, 7, 0, 0, 0]])
    longer_pad = torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0, 0]])
    assert torch.allclose(model(short), model(longer_pad), atol=1e-6)


# --- analysis ---------------------------------------------------------------------------
def test_mention_matrix_and_lengths():
    import pandas as pd

    df = pd.DataFrame({"post": ["my depression is bad", "ptsd and depressed", "fine day", "anxious again"],
                       "label": ["depression", "ptsd", "none", "anxiety"]})
    m = mention_matrix(df)
    assert m.loc["ptsd", "depression"] == 100 and m.loc["none", "depression"] == 0
    assert m.loc["anxiety", "anxiety"] == 100
    assert words_per_post(df)["none"] == 2


# --- end to end on the invented sample -------------------------------------------------
def test_run_script_ml(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), "--family", "ml", "--data", str(SAMPLE),
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(tmp_path / "ml.csv")))
    assert [x["model"] for x in rows] == list(CLASSIFIERS)
    assert (tmp_path / "details" / "LinearSVC_confusion.csv").exists()


# --- the paper's own tables -------------------------------------------------------------
def read(name):
    return list(csv.DictReader(open(ROOT / "paper_results" / name)))


def test_table4_f1_is_harmonic_mean_except_depression():
    """F1 = 2PR/(P+R) holds within rounding for five classes; depression is listed in ERRATA.md."""
    for r in read("table4_roberta_per_class.csv"):
        p, rec, f1 = float(r["precision"]), float(r["recall"]), float(r["f1"])
        hm = 2 * p * rec / (p + rec)
        if r["class"] == "depression":
            assert round(hm, 2) == 0.79 and f1 == 0.70
        else:
            assert abs(hm - f1) <= 0.011, r


def test_table2_total():
    total = sum(int(r["posts"]) for r in read("table2_class_counts.csv"))
    assert total == 16933                      # the paper prints 16,930 (see ERRATA.md)
    assert 13726 + 1716 + 1488 == 16930        # split sizes in Section 3.2


def test_roberta_is_best_in_table3():
    rows = read("table3_overall.csv")
    best = max(rows, key=lambda r: float(r["accuracy"]))
    assert best["model"] == "RoBERTa" and float(best["accuracy"]) == 0.83
