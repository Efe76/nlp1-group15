"""Build a TweetEval-sentiment pickle in the same layout as cross_validation_sets.pkl.

TweetEval labels: 0 = negative, 1 = neutral, 2 = positive.
SST-2 labels:     0 = negative, 1 = positive.
Neutral tweets are dropped and positive is remapped 2 -> 1, so the label space matches SST-2.

Output layout (single "fold" 0, so --fold 0 works in the existing scripts):
    [ {0: {"training": [(text, label), ...], "validation": [...], "test": [...]}} ]
"""
import argparse
import pickle
import random

from datasets import load_dataset


def to_binary(split):
    return [(ex["text"], 0 if ex["label"] == 0 else 1) for ex in split if ex["label"] != 1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_path", default="part3/data/tweeteval_sets.pkl")
    p.add_argument("--max_train", type=int, default=None,
                   help="Subsample training set (e.g. to match SST-2 fold size)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ds = load_dataset("tweet_eval", "sentiment")
    train, val, test = to_binary(ds["train"]), to_binary(ds["validation"]), to_binary(ds["test"])

    if args.max_train is not None and args.max_train < len(train):
        random.Random(args.seed).shuffle(train)
        train = train[: args.max_train]

    for name, s in [("training", train), ("validation", val), ("test", test)]:
        pos = sum(l for _, l in s)
        print(f"{name}: {len(s)} examples ({pos} positive, {len(s) - pos} negative)")

    sets = [{0: {"training": train, "validation": val, "test": test}}]
    with open(args.output_path, "wb") as f:
        pickle.dump(sets, f)
    print(f"Saved to {args.output_path}")

    # Eval scripts only predict on "validation", so put the test split there.
    # Repeated under folds 0-4 so that running without --fold scores each of the 5 SST-2
    # fold adapters on the same tweets (5 OOD scores, comparable to metrics_per_fold.csv).
    test_path = args.output_path.replace(".pkl", "_test.pkl")
    with open(test_path, "wb") as f:
        pickle.dump([{fold: {"training": train, "validation": test} for fold in range(5)}], f)
    print(f"Saved test split (as 'validation', folds 0-4) to {test_path}")
