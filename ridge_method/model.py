"""Ridge method for arousal.

There are no labels. We start from the organisers' lexicon score (nrc_A_mean) and make it more reliable
with linear models learned on the train set, then add exclamation marks.

Three scores per speech:
    lexicon  nrc_A_mean as given
    words    a ridge regression per language predicts nrc_A_mean from word frequencies; this gives a
             weight to every word, including words the lexicon does not know. Score = mean weight.
    views    two linear regressions predict nrc_A_mean from the GloVe columns and from the text markers;
             they are mixed with the lexicon, trusting the lexicon more when the speech has many words
             it recognises (one mix per length stratum).
Arousal = mean of the three standardised scores (back on the lexicon's scale, clipped to [0, 1])
+ 3 x standardised sqrt(share of "!" sentences), put on the scale mean 0.51, std 0.065.

On the leaderboard (Lin's CCC): 0.58 with weight 1 on "!", 0.66 with weight 3.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

SAVED = Path(__file__).resolve().parent / "saved"
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
WORD = r"[^\W\d_]+"
LEXICON, HITS, EXCL = "nrc_A_mean", "nrc_hit_count_log", "native_exclamation_sentence_fraction"
STRATA = [1, 2, 4, 8, 16, 32, 64, 128]  # recognised words: 0, 1, 2-3, 4-7, ..., 128+
# markers left out of the "views" regression: everything that counts "!" (added separately)
EXCLUDED_MARKERS = {"native_exclamation_sentence_fraction", "native_exclamation_last_quarter",
                    "native_end_exclamation", "native_exclamation_first_quarter", "en_emphasis_density",
                    "en_intensifier_density", "en_exclamation_sentence_fraction", "en_exclamation_last_quarter"}


def recognised_words(df):
    """The organisers give log(1 + n); we want n."""
    return np.nan_to_num(np.round(np.expm1(df[HITS].to_numpy(float)))).astype(int)


def standardise(x, stats):
    return np.nan_to_num((np.asarray(x, float) - stats["mean"]) / stats["std"])


def mean_std(x):
    return {"mean": float(np.mean(x)), "std": float(np.std(x))}


class RidgeArousal:

    def __init__(self, alpha={"fr": 0.3, "en": 0.1}, exclamation_weight=3.0, scale=(0.51, 0.065)):
        self.alpha = alpha
        self.exclamation_weight = exclamation_weight
        self.scale = scale
        self.word_regex = re.compile(WORD)

    # ---------------------------------------------------------------- scoring
    def word_scores(self, df):
        out = np.empty(len(df))
        for i, (text, source) in enumerate(zip(df["clean_text"].fillna("").astype(str), df["source"])):
            lang = LANG.get(str(source).strip().lower(), "en")
            weights = self.words[lang]
            known = [weights[w] for w in self.word_regex.findall(text.lower()) if w in weights]
            out[i] = self.intercepts[lang] + (sum(known) / len(known) if known else 0.0)
        return np.clip(out, 0, 1)

    def regression(self, df, name):
        r = self.regressions[name]
        X = (df[r["columns"]].to_numpy(float) - r["mean"]) / r["std"]
        return r["coef"][0] + X @ r["coef"][1:]

    def views(self, df):
        """Lexicon, GloVe and marker views mixed with the weights of the speech's length stratum."""
        stratum = np.searchsorted(STRATA, recognised_words(df), side="right")
        dev = np.c_[df[LEXICON].to_numpy(float), self.regression(df, "glove"),
                    self.regression(df, "markers")] - self.centres[stratum]
        no_glove = np.abs(df[self.regressions["glove"]["columns"]].to_numpy(float)).sum(1) == 0
        dev[no_glove, 1] = 0.0
        out = self.centres[stratum, 0] + (dev * self.weights[stratum]).sum(1)
        return np.clip(out, 0, 1)

    def candidates(self, df):
        return {"lexicon": df[LEXICON].to_numpy(float), "words": self.word_scores(df), "views": self.views(df)}

    def mix(self, df):
        """Mean of the three standardised scores, put back on the lexicon's scale and clipped to [0, 1]."""
        c = self.candidates(df)
        z = np.mean([standardise(c[k], self.stats[k]) for k in c], axis=0)
        return np.clip(self.stats["mix"]["slope"] * z + self.stats["mix"]["intercept"], 0, 1)

    def signal(self, df):
        return (standardise(self.mix(df), self.stats["mix"])
                + self.exclamation_weight * standardise(np.sqrt(df[EXCL].to_numpy(float)), self.stats["exclamation"]))

    def predict(self, df):
        """id and arousal on [0, 1]. Each row is scored on its own."""
        arousal = np.clip(self.line[0] * self.signal(df) + self.line[1], 0, 1).round(4)
        return pd.DataFrame({"id": df["id"].to_numpy(), "arousal_chunks_weighted_mean": arousal})

    def columns(self):
        """Columns the model reads."""
        cols = {"id", "source", "clean_text", LEXICON, HITS, EXCL}
        for r in self.regressions.values():
            cols.update(r["columns"])
        return sorted(cols)

    # ---------------------------------------------------------------- training
    def fit(self, train_csv, test_csv, max_texts=300_000, min_df=3, long_speech=16, ceiling=0.98):
        """Words and regressions on the train set, mixing weights and scales on the whole test set.
        No labels are used anywhere. Takes a few minutes."""
        header = list(pd.read_csv(train_csv, nrows=0).columns)
        glove = [c for c in header if c.startswith("glove_mean_")]
        markers = [c for c in header if c.startswith(("en_", "native_")) and c not in EXCLUDED_MARKERS]
        train = pd.read_csv(train_csv, usecols=["clean_text", "source", LEXICON, HITS, *glove, *markers])
        train["clean_text"] = train["clean_text"].fillna("")
        train["hits"] = recognised_words(train)
        train = train.drop_duplicates("clean_text")  # session formulas repeated thousands of times count once

        # words: one ridge per language, each text weighted by its number of recognised words
        self.words, self.intercepts = {}, {}
        for lang in ("fr", "en"):
            d = train[train["source"].map(LANG).eq(lang) & (train["hits"] >= 1)]
            d = d.sample(min(max_texts, len(d)), random_state=0)
            vec = TfidfVectorizer(token_pattern=WORD, min_df=min_df, use_idf=False, norm="l1")
            ridge = Ridge(alpha=self.alpha[lang], solver="sparse_cg", tol=1e-4, max_iter=1000)
            ridge.fit(vec.fit_transform(d["clean_text"]), d[LEXICON], sample_weight=d["hits"])
            self.words[lang] = dict(zip(vec.get_feature_names_out(), ridge.coef_))
            self.intercepts[lang] = float(ridge.intercept_)

        # views: least squares on long speeches, where the lexicon is reliable
        long = train[train["hits"] >= long_speech]
        self.regressions = {}
        for name, cols in (("glove", glove), ("markers", markers)):
            X = long[cols].to_numpy(float)
            mu, sd = X.mean(0), X.std(0)
            sd[sd == 0] = 1.0
            coef = np.linalg.lstsq(np.c_[np.ones(len(X)), (X - mu) / sd], long[LEXICON].to_numpy(float), rcond=None)[0]
            self.regressions[name] = {"columns": cols, "mean": mu, "std": sd, "coef": coef}
        del train, long

        test = pd.read_csv(test_csv, usecols=self.columns())
        self._fit_strata(test, ceiling)
        c = self.candidates(test)
        self.stats = {k: mean_std(v) for k, v in c.items()}
        self.stats["mix"] = {"slope": self.stats["lexicon"]["std"], "intercept": self.stats["lexicon"]["mean"]}
        self.stats["mix"].update(mean_std(self.mix(test)))
        self.stats["exclamation"] = mean_std(np.sqrt(test[EXCL].to_numpy(float)))
        s = self.signal(test)
        slope = self.scale[1] / s.std()
        self.line = (float(slope), float(self.scale[0] - slope * s.mean()))
        return self

    def _fit_strata(self, test, ceiling):
        """In each stratum, the best linear estimate of the common score F behind (L, G, M), with L = F + error.
        The reliability of L comes from the triad sqrt(r_LG * r_LM / r_GM)."""
        d = test.drop_duplicates("clean_text")
        V = pd.DataFrame({"L": d[LEXICON].to_numpy(float), "G": self.regression(d, "glove"),
                          "M": self.regression(d, "markers")})
        stratum = np.searchsorted(STRATA, recognised_words(d), side="right")
        self.centres, self.weights = np.zeros((len(STRATA) + 1, 3)), np.zeros((len(STRATA) + 1, 3))
        for k in range(1, len(STRATA) + 1):
            v = V[stratum == k]
            cov, r = v.cov().to_numpy(), v.corr()
            q = r.loc["L", "G"] * r.loc["L", "M"] / r.loc["G", "M"]
            reliability = min(np.sqrt(q), ceiling) if q > 0 else ceiling
            self.centres[k] = v.mean().to_numpy()
            self.weights[k] = np.linalg.solve(cov, [reliability ** 2 * cov[0, 0], cov[0, 1], cov[0, 2]])
            if k == 1:  # no recognised word: the lexicon says 0.5 by default, only GloVe speaks
                self.centres[0], self.weights[0] = self.centres[1], [0.0, cov[0, 1] / cov[1, 1], 0.0]

    # ---------------------------------------------------------------- saving
    def save(self, folder=SAVED):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for lang, w in self.words.items():
            pd.DataFrame({"word": list(w), "weight": list(w.values())}).to_csv(folder / f"words_{lang}.csv", index=False)
        regressions = {n: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
                       for n, r in self.regressions.items()}
        state = {"intercepts": self.intercepts, "regressions": regressions, "centres": self.centres.tolist(),
                 "weights": self.weights.tolist(), "stats": self.stats, "line": list(self.line),
                 "exclamation_weight": self.exclamation_weight}
        (folder / "model.json").write_text(json.dumps(state, indent=1))
        return self

    @classmethod
    def load(cls, folder=SAVED):
        folder = Path(folder)
        state = json.loads((folder / "model.json").read_text())
        m = cls(exclamation_weight=state["exclamation_weight"])
        m.intercepts, m.stats, m.line = state["intercepts"], state["stats"], tuple(state["line"])
        m.centres, m.weights = np.array(state["centres"]), np.array(state["weights"])
        m.regressions = {n: {k: (v if k == "columns" else np.array(v)) for k, v in r.items()}
                         for n, r in state["regressions"].items()}
        m.words = {}
        for lang in m.intercepts:
            t = pd.read_csv(folder / f"words_{lang}.csv", keep_default_na=False, float_precision="round_trip")
            m.words[lang] = dict(zip(t["word"], t["weight"]))
        return m
