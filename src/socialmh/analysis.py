"""The dataset analysis in Section 5 of the paper.

* Average number of words per post for each class (the paper notes depression posts are
  about 53% shorter than PTSD posts).
* How often a class name appears in posts of other classes (for example the word
  "depression" in 31% of bipolar posts).
"""

from __future__ import annotations

import re

import pandas as pd

from .data import LABELS

# Words that count as mentioning each class.
MENTIONS = {
    "adhd": r"\badhd\b",
    "anxiety": r"\banxi(?:ety|ous)\b",
    "bipolar": r"\bbipolar\b",
    "depression": r"\bdepress(?:ion|ed|ive)?\b",
    "ptsd": r"\bptsd\b",
}


def words_per_post(df: pd.DataFrame, field: str = "post") -> pd.Series:
    lengths = df[field].fillna("").str.split().str.len()
    return lengths.groupby(df["label"]).mean().reindex(LABELS)


def mention_matrix(df: pd.DataFrame, field: str = "post", patterns: dict[str, str] = MENTIONS) -> pd.DataFrame:
    """Rows: class of the post. Columns: term searched. Cells: % of posts mentioning it."""
    text = df[field].fillna("").str.lower()
    out = {term: text.str.contains(re.compile(p)).groupby(df["label"]).mean() * 100
           for term, p in patterns.items()}
    return pd.DataFrame(out).reindex(LABELS)
