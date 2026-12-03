"""Final run: valence from the lexicon method, arousal from the ridge method.

    python final/run.py                                         # whole test set (or the sample)
    python final/run.py --input data/x_train_final.csv --rows 10000

or from Python, the way the organisers do it:

    import pandas as pd
    from final.run import predict
    df = pd.read_csv("data/x_train_final.csv", nrows=10000)
    pred = predict(df)      # id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lexicon_method import LexiconModel  # noqa: E402
from lexicon_method.model import COLUMNS as LEXICON_COLUMNS  # noqa: E402
from ridge_method import RidgeArousal  # noqa: E402

FULL_TEST = ROOT / "data" / "x_test_final.csv"
SAMPLE = ROOT / "data" / "x_test_sample.csv"  # 8,349 test speeches, in the repository
TEST = FULL_TEST if FULL_TEST.exists() else SAMPLE
TEMPLATE = ROOT / "data" / "y_test_zero.csv"
OUTPUT = ROOT / "final" / "output" / "submission.csv"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"


class Pipeline:
    """Both methods side by side. Keeps the lexicon model's own arousal for comparison."""

    def __init__(self):
        self.lexicon = LexiconModel()
        self.ridge = RidgeArousal.load()

    def columns(self):
        return sorted(set(LEXICON_COLUMNS) | set(self.ridge.columns()))

    def scores(self, df):
        """All the scores for each speech: the two submitted ones plus the lexicon model's details."""
        lex = self.lexicon.fit(df).score(df)
        out = df[["id", "source"]].reset_index(drop=True)
        out["valence"] = lex["valence"].to_numpy()                  # z-score within parliament
        out["arousal_lexicon"] = lex["arousal"].to_numpy()          # z-score within parliament
        out[A] = self.ridge.predict(df)[A].to_numpy()               # [0, 1]
        out[V] = (0.5 + 0.1 * out["valence"]).clip(0, 1).round(5)   # [0, 1]
        return out

    def predict(self, df):
        return self.scores(df)[["id", V, A]]


def predict(df):
    return Pipeline().predict(df)


def show(S, df, k=3):
    """A few things to look at: averages by parliament and the extreme speeches."""
    print("\nAverage by parliament")
    print(S.groupby("source")[[V, A]].agg(["mean", "std"]).round(3).to_string())
    print(f"\nCorrelation valence / arousal: {S[V].corr(S[A]):+.2f}")
    text = df["clean_text"].fillna("").astype(str).str.split().str.join(" ").to_numpy()
    S = S.assign(text=text).drop_duplicates("text")
    for title, rows in [("Most positive", S.nlargest(k, V)), ("Most negative", S.nsmallest(k, V)),
                        ("Most aroused", S.nlargest(k, A)), ("Calmest", S.nsmallest(k, A))]:
        print(f"\n{title}")
        for r in rows.itertuples():
            print(f"  [{r.source}] V {getattr(r, V):.2f}  A {getattr(r, A):.2f} | {r.text[:110]}")


def main():
    parser = argparse.ArgumentParser(description="Valence and arousal of parliamentary speeches.")
    parser.add_argument("--input", default=str(TEST), help="CSV with the organisers' columns (default: the test set, or the sample if it is absent)")
    parser.add_argument("--rows", type=int, help="read only the first N rows")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    t0 = time.time()
    pipe = Pipeline()
    df = pd.read_csv(args.input, usecols=pipe.columns(), nrows=args.rows, dtype={"id": str})
    print(f"{len(df):,} speeches read in {time.time() - t0:.0f} s")
    S = pipe.scores(df)
    sub = S[["id", V, A]]
    if Path(args.input).resolve() == FULL_TEST and args.rows is None:
        sub = pd.read_csv(TEMPLATE, usecols=["id"], dtype={"id": str}).merge(sub, on="id", how="left")
        sub = sub.fillna(0.5)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    print(f"Written {args.output} ({len(sub):,} rows) in {time.time() - t0:.0f} s")
    show(S, df)


if __name__ == "__main__":
    main()
