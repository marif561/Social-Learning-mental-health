# Data

The experiments use the Reddit mental-illness benchmark from Murarka, Radhakrishnan and
Ravichandran (2021), "Classification of mental illnesses on social media using RoBERTa"
(LOUHI workshop). It isn't redistributed here. Please get it from the original authors and
follow their terms.

## Expected format

One CSV per split:

```
data/reddit/
  train.csv
  dev.csv
  test.csv
```

| Column | Content |
|---|---|
| `title` | post title |
| `post` | post body |
| `class_name` | `adhd`, `anxiety`, `bipolar`, `depression`, `ptsd` or `none` (any case; `adha` is accepted) |

A numeric `class_id` column (0 to 5, in that order) works if `class_name` is missing. Names
like `train_data.csv` and `.tsv` files are also found.

This is the same format as [Mental-Illness-Social-Media](https://github.com/marif561/Mental-Illness-Social-Media),
so one copy of the data works for both repositories.

## Sample

`sample/` holds a few **invented** posts in this format so the code and tests run without
the real data. They are not from Reddit or from the benchmark, and scores on them mean nothing.
