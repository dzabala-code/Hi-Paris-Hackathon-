"""Lexicon method: an unsupervised linear model, no labels.

Every indicator is standardised within its parliament, then averaged with equal weights (Dawes 1979).

Arousal: what is left of the voice in a transcript (Cochrane et al. 2022): addressing the opponent,
questions, exclamations, interruptions, two register axes of the speech embeddings, against
procedure, numbers and proper names.

Valence: four families of evidence with independent errors, equal weights:
    position   approve, thank, support / disapprove, denounce, reject
    lexical    NRC valence of the words (English: our cleaned scoring; French: the organisers' NRC
               columns, computed on the English translation)
    embedding  projection of the GloVe mean on a seed-word valence axis (Gennaro & Ash 2022)
    conflict   minus arousal: conflict is negative in parliament (Proksch et al. 2019)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .features import LEXICONS, SpeechFeatures

HERE = Path(__file__).resolve().parent
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
ORGA = ["nrc_V_mean", "nrc_V_fraction_below_040", "numeric_token_fraction", "native_titlecase_word_fraction"]
FR_SOURCES = {"assemblee", "senat"}

AROUSAL = {"second_person": 1, "question_share": 1, "exclamation_share": 1, "interrupted": 1,
           "glove_PC1": 1, "glove_PC4": 1,
           "procedural_share": -1, "numeric_token_fraction": -1, "native_titlecase_word_fraction": -1}
VALENCE = {
    "position": {"en": {"stance": 1}, "fr": {"stance": 1}},
    "lexical": {"en": {"V_lex_shrunk": 1, "V_lex_intensity": 1, "V_balance": 1},
                "fr": {"nrc_V_mean": 1, "nrc_V_fraction_below_040": -1}},
    "embedding": {"en": {"glove_val_axis": 1}, "fr": {"glove_val_axis": 1}},
}
COLUMNS = ["id", "source", "clean_text", *ORGA, *GLOVE]  # what the model reads from the data


def signed_mean(Z, weights):
    return (Z[list(weights)].to_numpy() * np.array(list(weights.values()), float)).mean(axis=1)


class LexiconModel:
    """fit() learns the standardisation statistics on a reference sample, score() / predict() apply them."""

    def __init__(self, pca_path=HERE / "glove_pca.npy"):
        self.text_features = SpeechFeatures()
        self.valence_axis = np.loadtxt(LEXICONS / "glove_valence_axis.txt", comments="#")
        self.pca_path = Path(pca_path)
        self.pca = np.load(self.pca_path) if self.pca_path.exists() else None
        self.stats = {}

    def fit_pca(self, df):
        """Mean + 10 principal axes of the speech embeddings (every 7th non-empty speech)."""
        X = df[GLOVE].to_numpy()
        X = X[np.abs(X).sum(axis=1) > 0]
        mu = X.mean(axis=0)
        _, _, Vt = np.linalg.svd((X - mu)[::7], full_matrices=False)
        self.pca = np.vstack([mu, Vt[:10]])
        np.save(self.pca_path, self.pca)

    def indicators(self, df):
        F = df[["id", "source"]].join(self.text_features.table(df))
        X = df[GLOVE].to_numpy()
        F["glove_val_axis"] = X @ self.valence_axis
        P = (X - self.pca[0]) @ self.pca[1:].T
        F["glove_PC1"], F["glove_PC4"] = P[:, 0], P[:, 3]
        for c in ORGA:
            F[c] = df[c].to_numpy()
        F["nrc_V_mean"] = F["nrc_V_mean"].fillna(0.5)
        F["nrc_V_fraction_below_040"] = F["nrc_V_fraction_below_040"].fillna(0)
        return F

    def _standardise(self, Z, col, fit):
        """z-score of a column within each parliament."""
        if fit:
            self.stats[col] = Z.groupby("source")[col].agg(["mean", "std"])
        st = self.stats[col]
        mu, sd = Z["source"].map(st["mean"]), Z["source"].map(st["std"]).replace(0, 1)
        Z[col] = ((Z[col] - mu) / sd).fillna(0)

    def _combine(self, F, fit=False):
        Z = F.copy()
        inputs = set(AROUSAL) | {c for fam in VALENCE.values() for spec in fam.values() for c in spec}
        for c in sorted(inputs):
            self._standardise(Z, c, fit)
        Z["arousal"] = signed_mean(Z, AROUSAL)
        self._standardise(Z, "arousal", fit)
        fr = Z["source"].isin(FR_SOURCES).to_numpy()
        for fam, spec in VALENCE.items():
            Z[fam] = np.where(fr, signed_mean(Z, spec["fr"]), signed_mean(Z, spec["en"]))
            self._standardise(Z, fam, fit)
        Z["conflict"] = -Z["arousal"]
        Z["valence"] = Z[[*VALENCE, "conflict"]].mean(axis=1)
        self._standardise(Z, "valence", fit)
        return Z[["id", "source", "valence", "arousal", *VALENCE, "conflict"]]

    def fit(self, df, per_parliament=5000, seed=0):
        """Statistics from up to `per_parliament` random speeches of each parliament of df."""
        if self.pca is None:
            self.fit_pca(df)
        rng = np.random.RandomState(seed)
        rows = [np.flatnonzero(df["source"].eq(s)) for s in sorted(df["source"].dropna().unique())]
        ref = np.concatenate([rng.choice(r, min(per_parliament, len(r)), replace=False) for r in rows])
        self._combine(self.indicators(df.iloc[ref]), fit=True)
        return self

    def score(self, df, chunk=50_000):
        """z-scores (within parliament) of valence, arousal and the valence families."""
        parts = [self._combine(self.indicators(df.iloc[i:i + chunk])) for i in range(0, len(df), chunk)]
        return pd.concat(parts)

    def predict(self, df):
        """id, valence and arousal on [0, 1] (0.5 + 0.1 z, clipped). The scale is arbitrary."""
        if not self.stats:
            self.fit(df)
        Z = self.score(df)
        to_unit = lambda z: np.clip(0.5 + 0.1 * z, 0, 1).round(5).to_numpy()
        return pd.DataFrame({"id": Z["id"].to_numpy(),
                             "valence_chunks_weighted_mean": to_unit(Z["valence"]),
                             "arousal_chunks_weighted_mean": to_unit(Z["arousal"])})
