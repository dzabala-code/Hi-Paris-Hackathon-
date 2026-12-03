"""From the text of a speech to a row of indicators.

Each affective word gets its NRC valence and arousal (0.5 = neutral). The deviation from 0.5 is then
adjusted with VADER-style rules (Hutto & Gilbert 2014): negation flips it (x -0.74), an intensifier
amplifies it (x 1.5), a downtoner softens it (x 0.5), and after "but" / "mais" words count more
(x 1.5 after, x 0.5 before). Procedural sentences are skipped.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer

from . import rules

LEXICONS = Path(__file__).resolve().parent.parent / "lexicons"
TOKEN_RE = re.compile(r"[a-zà-öø-ÿœæ]+(?=n['’]t)|n['’]t|[a-zà-öø-ÿœæ]+['’]?", re.IGNORECASE)
K_SHRINK = 5  # pulls the score of a speech with few affective words toward neutral


def tokenize(sentence):
    return [t.lower().replace("’", "'") for t in TOKEN_RE.findall(sentence)]


class EnglishLexicon:
    """NRC-VAD v2.1, with its multi-word expressions ("fed up"), matched greedily."""

    def __init__(self, path=LEXICONS / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1.txt"):
        df = pd.read_csv(path, sep="\t", keep_default_na=False)
        df.columns = ["word", "V", "A", "D"]
        df["word"] = df["word"].astype(str).str.lower().str.strip()
        df = df.groupby("word")[["V", "A"]].mean()
        df = (df + 1) / 2  # v2.1 is on [-1, 1]
        self.terms = dict(zip(df.index, zip(df["V"], df["A"])))
        self.max_ngram = max(len(w.split()) for w in self.terms)

    def affective_terms(self, tokens):
        """(valence, arousal, position) of each lexicon term, longest match first, stop words skipped."""
        out, i = [], 0
        while i < len(tokens):
            for k in range(min(self.max_ngram, len(tokens) - i), 0, -1):
                term = " ".join(tokens[i:i + k])
                if term in self.terms:
                    if not (k == 1 and term in rules.EN_STOP):
                        out.append((*self.terms[term], i))
                    i += k
                    break
            else:
                i += 1
        return out


class FrenchLexicon:
    """French translation of NRC-VAD (v1). Unknown forms are looked up by their Snowball stem."""

    def __init__(self, path=LEXICONS / "French-NRC-VAD-Lexicon.txt"):
        df = pd.read_csv(path, sep="\t", keep_default_na=False)
        df.columns = ["en", "V", "A", "D", "word"]
        df = df[~df["word"].str.contains(" ")]
        df["word"] = df["word"].str.lower()
        self.stemmer = SnowballStemmer("french")
        words = df.groupby("word")[["V", "A"]].mean()
        stems = df.groupby(df["word"].map(self.stemmer.stem))[["V", "A"]].mean()
        self.words = dict(zip(words.index, zip(words["V"], words["A"])))
        self.stems = dict(zip(stems.index, zip(stems["V"], stems["A"])))
        self.cache = {}

    def lookup(self, token):
        if token not in self.cache:
            stem = self.stemmer.stem(token)
            self.cache[token] = self.words.get(token) or self.words.get(stem) or self.stems.get(stem)
        return self.cache[token]

    def affective_terms(self, tokens):
        out = []
        for i, tok in enumerate(tokens):
            if tok in rules.FR_STOP or len(tok) < 3:
                continue
            found = self.lookup(tok)
            if found is not None:
                out.append((*found, i))
        return out


class SpeechFeatures:
    """Turns speeches into indicators of valence and arousal."""

    def __init__(self):
        self.lexicons = {"en": EnglishLexicon(), "fr": FrenchLexicon()}

    @staticmethod
    def clean(text, source):
        t = str(text)
        if source == "us_congress":
            t = rules.SPEAKER_HEADER.sub("", t)
        t = rules.STAGE.sub(" ", t)
        return rules.ADDRESS.sub(" ", t)

    @staticmethod
    def stance(sentence, lang):
        """Weight of approving and of rejecting expressions in a sentence."""
        cut = rules.CONTRAST_RE[lang].search(sentence)
        pos = neg = 0.0
        for pol, fixed, rx in rules.STANCE_RE[lang]:
            for m in rx.finditer(sentence):
                p = pol
                if not fixed and rules.NEG_BEFORE.search(sentence[max(0, m.start() - 30):m.start()]):
                    p = -p
                w = 1.0 if cut is None else (0.5 if m.start() < cut.start() else 1.5)
                if p > 0:
                    pos += w
                else:
                    neg += w
        return pos, neg

    def counts(self, text, source):
        """Raw counts and sums for one speech."""
        lang = rules.LANG.get(source, "en")
        lex = self.lexicons[lang]
        neg, inten, down = rules.NEGATORS[lang], rules.INTENSIFIERS[lang], rules.DOWNTONERS[lang]
        c = dict.fromkeys(["n_tok", "n_aff", "sV", "sabsV", "s2V", "n_pos", "n_neg", "sA", "n_sent",
                           "n_excl", "n_quest", "n_proc", "n_second", "stance_pos", "stance_neg"], 0.0)

        for s in rules.SENTENCE_RE.split(self.clean(text, source)):
            if not s.strip():
                continue
            c["n_sent"] += 1
            if rules.PROCEDURAL.search(s):
                c["n_proc"] += 1
                continue
            sp, sn = self.stance(s, lang)
            c["stance_pos"] += sp
            c["stance_neg"] += sn
            c["n_excl"] += "!" in s
            c["n_quest"] += s.rstrip().endswith("?")
            toks = tokenize(s)
            c["n_tok"] += len(toks)
            c["n_second"] += sum(t in rules.SECOND_PERSON[lang] for t in toks)
            cut = max((j for j, t in enumerate(toks) if t in rules.CONTRAST[lang]), default=-1)

            for v, a, j in lex.affective_terms(toks):
                e, ea = v - 0.5, a - 0.5
                window = toks[max(0, j - 3):j]
                ne_pas = (lang == "fr" and j > 0 and toks[j - 1] in rules.FR_NE
                          and any(w in rules.FR_NE_CLOSERS for w in toks[j + 1:j + 4]))
                if ne_pas or any(w in neg for w in window):
                    e *= -0.74
                if any(w in inten for w in window[-2:]):
                    e, ea = e * 1.5, ea + 0.1
                elif any(w in down for w in window[-2:]):
                    e, ea = e * 0.5, ea - 0.1
                if cut >= 0:
                    e *= 0.5 if j < cut else 1.5
                c["n_aff"] += 1
                c["sV"] += e
                c["sabsV"] += abs(e)
                c["s2V"] += e * abs(e)
                c["n_pos"] += e > 0.1
                c["n_neg"] += e < -0.1
                c["sA"] += ea

        raw = str(text)
        c["starts_cut"] = float(bool(re.match(r"^\s*(?:…|\.\.\.)", raw)))
        c["ends_cut"] = float(bool(re.search(r"(?:…|\.\.\.)\s*(?:\([^)]*\))?\s*$", raw)))
        return c

    def table(self, df):
        """One row of indicators per speech (df needs clean_text and source)."""
        F = pd.DataFrame([self.counts(t, s) for t, s in zip(df["clean_text"], df["source"])], index=df.index)
        n, k = F["n_aff"], K_SHRINK
        sents = F["n_sent"].clip(lower=1)
        return pd.DataFrame({
            # valence
            "V_lex_shrunk": F["sV"] / (n + k),
            "V_lex_intensity": np.where(F["sabsV"] > 0, F["s2V"] / F["sabsV"].clip(lower=1e-9), 0.0),
            "V_balance": (F["n_pos"] - F["n_neg"]) / (F["n_pos"] + F["n_neg"] + k),
            "stance": (F["stance_pos"] - F["stance_neg"]) / (F["stance_pos"] + F["stance_neg"] + 1),
            # arousal
            "exclamation_share": F["n_excl"] / sents,
            "question_share": F["n_quest"] / sents,
            "second_person": F["n_second"] / F["n_tok"].clip(lower=1),
            "interrupted": F["starts_cut"] + F["ends_cut"],
            "procedural_share": F["n_proc"] / sents,
        }, index=df.index)
