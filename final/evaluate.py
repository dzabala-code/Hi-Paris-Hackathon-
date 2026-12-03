"""Check the models without the leaderboard, on 360 test speeches annotated blind (validation/).

The annotations (valence and arousal on 1-5 scales) were made by an LLM (Claude) reading each speech,
without seeing any score. gold = development set (looked at while designing the features),
gold2 and gold3 = annotated after the design was frozen.

    python final/evaluate.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ROOT, TEST, A, Pipeline  # noqa: E402

SETS = ["gold", "gold2", "gold3"]


def load_gold():
    parts = []
    for name in SETS:
        texts = pd.read_csv(ROOT / "validation" / f"{name}_sample_texts.csv", dtype={"id": str})
        notes = pd.read_csv(ROOT / "validation" / f"{name}_annotations.csv").set_index("idx")
        parts.append(texts.join(notes)[["id", "V", "A"]].assign(set=name))
    return pd.concat(parts, ignore_index=True)


def main(per_parliament=5000):
    gold = load_gold()
    pipe = Pipeline()
    x = pd.read_csv(TEST, usecols=pipe.columns() + ["nrc_A_mean"], dtype={"id": str})

    # the lexicon model is standardised on a random reference sample, as in run.py
    pipe.lexicon.fit(x, per_parliament=per_parliament)
    d = x[x["id"].isin(gold["id"])]
    S = d[["id", "nrc_V_mean", "nrc_A_mean"]].reset_index(drop=True)
    Z = pipe.lexicon.score(d)
    S["valence (lexicon method)"] = Z["valence"].to_numpy()
    S["arousal (lexicon method)"] = Z["arousal"].to_numpy()
    S["arousal (ridge method)"] = pipe.ridge.predict(d)[A].to_numpy()
    m = gold.merge(S, on="id")

    rows = []
    for target, cols in [("V", ["nrc_V_mean", "valence (lexicon method)"]),
                         ("A", ["nrc_A_mean", "arousal (lexicon method)", "arousal (ridge method)"])]:
        for c in cols:
            r = {"score": c}
            for name in SETS + ["all"]:
                g = m if name == "all" else m[m["set"] == name]
                r[name] = spearmanr(g[c].fillna(0.5), g[target])[0]
            rows.append(r)
    print(f"Spearman with the annotations ({len(m)} speeches)\n")
    print(pd.DataFrame(rows).set_index("score").round(2).to_string())


if __name__ == "__main__":
    main()
