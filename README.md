<div align="center">

# Mental Illness Classification on Social Media Texts

**Deep learning and transfer learning on Reddit posts**

[![tests](https://github.com/marif561/Social-Learning-mental-health/actions/workflows/ci.yml/badge.svg)](https://github.com/marif561/Social-Learning-mental-health/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2207.01012-b31b1b.svg)](https://arxiv.org/abs/2207.01012)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Iqra Ameer, Muhammad Arif, Grigori Sidorov, Helena Gómez-Adorno, Alexander Gelbukh<br>
Centro de Investigación en Computación, Instituto Politécnico Nacional, Mexico<br>
IIMAS, Universidad Nacional Autónoma de México

</div>

During the COVID-19 lockdowns many people turned to Reddit to talk about their mental health. This project takes a Reddit post and predicts one of six labels: **ADHD, anxiety, bipolar disorder, depression, PTSD** or **none**. It compares three families of models on the same data: classical machine learning, recurrent and convolutional networks, and fine-tuned transformers.

RoBERTa does best, with **0.83 accuracy and 0.83 F1**.

> The follow-up journal paper (Computación y Sistemas, 2024), which adds late-fusion Transformers over the post title and body, has its own repository: [marif561/Mental-Illness-Social-Media](https://github.com/marif561/Mental-Illness-Social-Media).

## Results from the paper

Test set, Table 3.

| Family | Model | Accuracy | F1 |
|---|---|---:|---:|
| Classical ML | Linear SVC | 0.79 | 0.80 |
| | Logistic Regression | 0.79 | 0.80 |
| | Multinomial Naive Bayes | 0.74 | 0.75 |
| | Random Forest | 0.75 | 0.76 |
| Deep learning | GRU | 0.62 | 0.64 |
| | Bi-GRU | 0.63 | 0.65 |
| | CNN | 0.64 | 0.65 |
| | LSTM | 0.76 | 0.77 |
| | Bi-LSTM | 0.78 | 0.79 |
| Transfer learning | BERT | 0.78 | 0.80 |
| | XLNet | 0.79 | 0.80 |
| | **RoBERTa** | **0.83** | **0.83** |

RoBERTa per class, Table 4:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| ADHD | 0.85 | 0.83 | 0.84 |
| Anxiety | 0.73 | 0.78 | 0.76 |
| Bipolar | 0.83 | 0.76 | 0.80 |
| Depression | 0.76 | 0.83 | 0.70* |
| PTSD | 0.90 | 0.87 | 0.88 |
| None | 0.99 | 0.96 | 0.98 |

\* From the printed precision and recall this should be 0.79. See [paper_results/ERRATA.md](paper_results/ERRATA.md).

What stands out:

* The model almost never mistakes a "none" post for an illness (F1 0.98), so false alarms are rare.
* ADHD and PTSD are the easiest illnesses to spot. Depression and anxiety are the hardest.
* Depression and anxiety posts are the shortest, and the words themselves show up all over other classes. "Depression" appears in 31% of bipolar posts, and "anxiety" in 20% of PTSD posts. `scripts/analyze.py` reproduces this analysis on your copy of the data.

## Dataset

The Reddit benchmark from [Murarka, Radhakrishnan and Ravichandran (2021)](https://aclanthology.org/2021.louhi-1.7/). The paper uses 16,930 posts: 13,726 train, 1,716 dev and 1,488 test.

| Class | Posts |
|---|---:|
| ADHD | 3,023 |
| Anxiety | 2,973 |
| Bipolar | 2,956 |
| Depression | 3,004 |
| PTSD | 2,499 |
| None | 2,478 |

The data belongs to its authors and is not included here. Put `train.csv`, `dev.csv` and `test.csv` in `data/reddit/` with the columns `title`, `post` and `class_name`. Details are in [data/README.md](data/README.md). `data/sample/` has a few invented posts in the same format, so everything runs without the real data.

## Quick start

```bash
git clone https://github.com/marif561/Social-Learning-mental-health.git
cd Social-Learning-mental-health
pip install -e ".[deep,transformers,dev]"

python scripts/run.py --family ml                     # Linear SVC, LR, NB, RF
python scripts/run.py --family dl                     # GRU, Bi-GRU, CNN, LSTM, Bi-LSTM
python scripts/run.py --family tl --models RoBERTa    # GPU recommended
python scripts/analyze.py --data data/reddit          # words per post, cross-class mentions
```

Add `--data data/sample` to any command to try it on the invented posts. Each run writes `results/<family>.csv` with accuracy, weighted F1 and macro F1, plus a per-class report and confusion matrix for every model in `results/details/`.

`bash scripts/run_all.sh` runs all twelve models.

## Methods

**Preprocessing** (Section 3.2): lowercase, remove punctuation, remove stop words, and shorten stretched words ("sooooo" becomes "soo"). Transformers get the raw text, since their tokenizers handle it.

**Classical ML** (Section 4.1): TF-IDF over word 1 to 3-grams, keeping the top 1,000 features, with Linear SVC, Logistic Regression, Multinomial Naive Bayes and Random Forest.

**Deep learning** (Section 4.2): GRU, Bi-GRU, CNN, LSTM and Bi-LSTM, each with 3 layers of 64 units, 10 epochs, batch size 64, dropout 0.001 and Adam.

**Transfer learning** (Section 4.3): `bert-base-uncased`, `xlnet-base-cased` and `roberta-base`, fine-tuned for six-way classification.

### Where the paper leaves things open

The paper doesn't give every setting, so some choices here are mine. They're all in `configs/`:

| Setting | Used here |
|---|---|
| Embeddings for the RNN/CNN models | trainable, 128 dimensions, vocabulary of 30,000 words |
| Learning rate and max length for RNN/CNN | 0.001, 256 tokens |
| CNN loss | cross-entropy. The paper says "sigmoid", but the six classes are mutually exclusive |
| Transformer fine-tuning | learning rate 2e-5, 3 epochs, batch 16, 256 tokens, best dev checkpoint |
| Which F1 average | weighted and macro are both reported |
| Input text | post body by default; `--field both` adds the title |

So your numbers can differ from the paper's.

## Tests

```bash
pytest -q
```

15 tests, no GPU or downloads needed. They cover the preprocessing, all twelve models (the transformer path uses a tiny BERT built on the fly), the analysis, the run script, and consistency checks on the paper's own tables.

## Layout

```
src/socialmh/
  data.py         loading, labels, preprocessing
  classical.py    TF-IDF + four classifiers
  deep.py         GRU, Bi-GRU, CNN, LSTM, Bi-LSTM in PyTorch
  transfer.py     BERT, XLNet, RoBERTa fine-tuning
  metrics.py      accuracy, F1, per-class report, confusion matrix
  analysis.py     words per post and cross-class mentions
configs/          settings for each model family
scripts/          run.py, analyze.py, run_all.sh
paper_results/    Tables 2 to 4 as CSV, plus ERRATA.md
data/sample/      invented example posts
tests/
```

## A note on use

This is research code. A model that reads Reddit posts is not a diagnosis and shouldn't be used to label real people. If you're struggling, please talk to someone you trust or a mental health professional.

## Citation

```bibtex
@article{ameer2022mental,
  title   = {Mental Illness Classification on Social Media Texts using Deep Learning and Transfer Learning},
  author  = {Ameer, Iqra and Arif, Muhammad and Sidorov, Grigori and G{\'o}mez-Adorno, Helena and Gelbukh, Alexander},
  journal = {arXiv preprint arXiv:2207.01012},
  year    = {2022}
}
```

## License

Code under MIT, see [LICENSE](LICENSE). The dataset keeps its original terms.
