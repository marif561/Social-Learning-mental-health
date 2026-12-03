"""Data loading and preprocessing for the Reddit mental-illness benchmark (Murarka et al., 2021).

Expected input: one CSV per split (``train``, ``dev``, ``test``) with columns ``title``,
``post`` and ``class_name``. This is the same format as the companion repository
marif561/Mental-Illness-Social-Media.

Preprocessing follows Section 3.2 of the paper: lowercase, remove punctuation, remove stop
words and normalise elongated words. The dataset already had URLs and usernames removed.
"""

from __future__ import annotations

import re
import string
from pathlib import Path

import pandas as pd

LABELS = ["adhd", "anxiety", "bipolar", "depression", "ptsd", "none"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ALIASES = {"adha": "adhd", "control": "none", "no": "none",
           "post-traumatic stress disorder": "ptsd", "attention deficit hyperactivity disorder": "adhd"}
FIELDS = ("post", "title", "both")

PUNCT = re.compile(f"[{re.escape(string.punctuation)}’‘“”…]")
ELONGATED = re.compile(r"(\w)\1{2,}")          # "sooooo" -> "soo"
SPACES = re.compile(r"\s+")


def _stopwords() -> frozenset[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS)


def normalise_label(label) -> str:
    key = ALIASES.get(str(label).strip().lower(), str(label).strip().lower())
    if key not in LABEL2ID:
        raise ValueError(f"Unknown label {label!r}; expected one of {LABELS}")
    return key


def preprocess(text: str, remove_stopwords: bool = True, stopwords: frozenset[str] | None = None) -> str:
    """Lowercase, strip punctuation, shorten character runs of 3+ to 2, drop stop words."""
    text = str(text).lower()
    text = PUNCT.sub(" ", text)
    text = ELONGATED.sub(r"\1\1", text)
    tokens = SPACES.sub(" ", text).strip().split(" ")
    if remove_stopwords:
        sw = stopwords if stopwords is not None else _stopwords()
        tokens = [t for t in tokens if t and t not in sw]
    return " ".join(t for t in tokens if t)


def find_split(data_dir: str | Path, split: str) -> Path:
    data_dir = Path(data_dir)
    for name in (f"{split}.csv", f"{split}_data.csv", f"{split}.tsv"):
        if (data_dir / name).exists():
            return data_dir / name
    raise FileNotFoundError(f"No {split} file in {data_dir}")


def load_split(path: str | Path, title_col: str = "title", post_col: str = "post",
               label_col: str = "class_name") -> pd.DataFrame:
    path = str(path)
    df = pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")
    out = pd.DataFrame({
        "title": df[title_col].fillna("").astype(str) if title_col in df else "",
        "post": df[post_col].fillna("").astype(str) if post_col in df else "",
    })
    if label_col in df:
        out["label"] = [normalise_label(x) for x in df[label_col]]
    elif "class_id" in df:
        out["label"] = [LABELS[int(i)] for i in df["class_id"]]
    else:
        raise KeyError(f"No {label_col!r} or 'class_id' column in {path}")
    out["label_id"] = out["label"].map(LABEL2ID)
    return out


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(load_split(find_split(data_dir, s)) for s in ("train", "dev", "test"))  # type: ignore[return-value]


def texts(df: pd.DataFrame, field: str = "post", clean: bool = True) -> list[str]:
    """Model input. ``post`` (default) is the body; ``both`` joins title and body."""
    if field == "post":
        raw = df["post"]
    elif field == "title":
        raw = df["title"]
    elif field == "both":
        raw = df["title"] + " . " + df["post"]
    else:
        raise ValueError(f"field must be one of {FIELDS}")
    if not clean:
        return raw.tolist()
    sw = _stopwords()
    return [preprocess(t, stopwords=sw) for t in raw]
