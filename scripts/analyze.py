"""Section 5 dataset analysis: words per post and cross-class mentions.

    python scripts/analyze.py --data data/reddit --split train
"""

import argparse

from socialmh.analysis import mention_matrix, words_per_post
from socialmh.data import find_split, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/reddit")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()
    df = load_split(find_split(args.data, args.split))

    wpp = words_per_post(df)
    print("Average words per post\n" + wpp.round(1).to_string())
    if wpp.get("ptsd") and wpp.get("depression"):
        diff = 100 * (1 - wpp["depression"] / wpp["ptsd"])
        print(f"\ndepression posts are {abs(diff):.0f}% {'shorter' if diff >= 0 else 'longer'} than ptsd posts "
              "(the paper reports about 53% shorter)")
    print("\n% of posts (rows) that mention each term (columns)\n" + mention_matrix(df).round(1).to_string())


if __name__ == "__main__":
    main()
