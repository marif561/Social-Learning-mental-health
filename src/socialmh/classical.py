"""Classical machine learning (Section 4.1).

Word n-grams with N from 1 to 3, the 1,000 features with the highest TF-IDF values, and four
classifiers: Linear SVC, Logistic Regression, Multinomial Naive Bayes and Random Forest.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

CLASSIFIERS = {
    "LinearSVC": lambda seed: LinearSVC(random_state=seed),
    "LR": lambda seed: LogisticRegression(max_iter=2000, random_state=seed),
    "NB": lambda seed: MultinomialNB(),
    "RF": lambda seed: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
}


def make_pipeline(name: str, ngram_range: tuple[int, int] = (1, 3), max_features: int = 1000,
                  seed: int = 42) -> Pipeline:
    if name not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier {name!r}; choose from {list(CLASSIFIERS)}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)),
        ("clf", CLASSIFIERS[name](seed)),
    ])
