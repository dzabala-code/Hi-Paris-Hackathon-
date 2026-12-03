# Valence and arousal of parliamentary speeches

Hi!Paris hackathon 2026, team of 5, ranked 21st out of 65 teams. Pre-trained Transformers were not
allowed. For each speech (Assemblée nationale, Sénat, UK Commons, US Congress) we predict
`valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` on a 0-1 scale.

There are no training labels, so neither method is trained on the target. We tried two approaches
and kept the better one for each dimension:

| | method | used for |
|---|---|---|
| `lexicon_method/` | NRC lexicon + hand-written rules, equal-weight linear index | valence |
| `ridge_method/` | ridge regressions that extend the organisers' NRC score, plus exclamation marks | arousal |

`final/` runs both and writes the submission.

**My part:** I mainly built the lexicon method (`lexicon_method/`): the cleaning of the transcripts,
the negation / contrast / stance rules, the equal-weight model and its validation. The ridge method
was mostly built by my teammates.

## Results at a glance

![Leaderboard scores](docs/leaderboard.png)

Both submitted scores are well above the organisers' NRC baseline. Arousal goes from 0.09 to 0.66.

![Agreement with annotated speeches](docs/agreement.png)

On 360 test speeches annotated blind by an LLM (not by people, see the caveat below), the lexicon method agrees about twice as well as the plain
NRC average. On arousal it even beats the ridge, which the leaderboard ranks first (more on this
below).

![Example speeches](docs/examples.png)

Real speeches from the test set with the scores we submit. Thanks and congratulations come out
positive; "ridicule", "absurde" and "grotesque" come out negative. Most mistakes look like the
drug-use question: the topic sounds negative, but the speaker takes no position. For arousal, short
exclamations are at the top and procedure ("I reserve the balance of my time", "La parole est
à...") is at the bottom.

![Arousal by parliament](docs/arousal_by_parliament.png)

UK and US speeches are calm and very similar to each other. French debates have a second bump of
speeches with exclamations and interruptions.

The figures come from `python final/make_figures.py` (a sample of one test speech in 25).

## Quick start

`data/x_test_sample.csv` (8,349 test speeches: 2,000 per parliament plus the 360 annotated ones) is
in the repository, so everything below runs right after cloning. The full test set (857 MB) is over
GitHub's file limit: put `x_test_final.csv` in `data/` and the scripts use it instead. On the
sample, scores are standardised on fewer speeches, so the numbers move in the second decimal
(valence 0.54 instead of 0.55 on the annotated speeches).

```bash
pip install -r requirements.txt
python final/run.py                                   # whole test set -> final/output/submission.csv
python final/run.py --input data/x_train_final.csv --rows 10000 --output pred.csv
python final/evaluate.py                              # agreement with the annotated speeches
python -m unittest discover tests                     # the text rules, on sentences written by hand
```

From Python:

```python
import pandas as pd
from final.run import predict

df = pd.read_csv("data/x_train_final.csv", nrows=10000)
pred = predict(df)   # id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
```

`final/demo.ipynb` does the same on a sample of the test set, with plots, a few sentences written by
hand and the evaluation.

## Layout

```
data/              test sample and submission template (full test set to add by hand)
lexicons/          NRC-VAD v2.1 (English), its French translation, a GloVe valence axis
lexicon_method/
    rules.py       stop lists, negators, intensifiers, stance patterns, procedural sentences
    features.py    EnglishLexicon, FrenchLexicon, SpeechFeatures: text -> indicators
    model.py       LexiconModel: standardise and average the indicators
    glove_pca.npy  principal axes of the speech embeddings (computed once on the test set)
ridge_method/
    model.py       RidgeArousal: fit / save / load / predict
    saved/         what fit() learned (word weights, regressions, mixing weights, scale)
final/
    run.py         Pipeline: valence from the lexicon method, arousal from the ridge method
    evaluate.py    Spearman with the annotated speeches
    make_figures.py the figures above
    demo.ipynb
docs/              the figures above
tests/             unit tests of the text rules
validation/        the annotated speeches
```

## Lexicon method (valence)

The organisers' `nrc_V_mean` is a plain average of word scores. On parliamentary text it is mostly
noise: in NRC v2, "have", "he", "will" or "hon. Friend" have strong positive scores, and the 25 most
frequent terms carry 20% of the corpus' valence. So we score the original text again:

1. Clean the text: speaker headers, stage directions and forms of address are removed,
   procedural sentences ("L'amendement n° 12 est adopté", "I yield back") are skipped.
2. Look up each word in NRC-VAD (English v2.1 with multi-word expressions; French translation with a
   stemmer for inflected forms), ignoring stop words and institutional nouns.
3. Adjust each word with rules taken from VADER (Hutto & Gilbert 2014): negation flips the sign,
   "very" amplifies, "slightly" softens, words after "but" / "mais" weigh more.
4. Stance: in parliament valence is a position, not a topic. "I welcome the funding for
   counter-terrorism" is positive. A small bilingual list of expressions catches approving and
   rejecting ("je remercie", "I support" / "inacceptable", "we oppose").

Valence is the equal-weight mean of four families, each standardised within its parliament:
position (stance), lexical (NRC words), embedding (GloVe mean projected on a positive/negative seed
axis) and conflict (minus arousal, since conflict is negative in parliament). Equal weights are a
deliberate choice: without labels, fitted weights would only fit noise (Dawes 1979).

About the embedding family: the organisers give the mean GloVe vector of each speech. To project it
on a valence axis we used the public GloVe 50d vectors of 48 seed words ("good", "thank", "shame",
"crisis"...). GloVe is a static word embedding, not a Transformer, and nothing is run at prediction
time. The family is also not essential: without it, valence on the annotated speeches stays at 0.55.

The same model also builds an arousal index: exclamations, questions, "vous"/"you", interrupted
speeches, two embedding axes, against procedure, numbers and proper names. It feeds the conflict
family.

The statistics used for standardising are computed on a random sample of the file being scored
(5,000 speeches per parliament), so scores are relative to that file.

## Ridge method (arousal)

Here the starting point is the organisers' `nrc_A_mean`, which we try to make more reliable:

- words: a ridge regression per language predicts `nrc_A_mean` from word frequencies on the train
  set. Every word gets a weight, including words NRC doesn't know. The speech's score is the mean
  weight of its words.
- views: two least-squares regressions predict `nrc_A_mean` from the 50 GloVe columns and from the
  text markers. They are mixed with the lexicon score, and the lexicon gets more trust when the
  speech has many recognised words (weights estimated per length stratum from the correlations
  between the three views).
- the three scores are standardised and averaged, then we add 3 x the standardised square root of
  the share of sentences ending in "!".

`RidgeArousal.load()` reads `ridge_method/saved/`, so prediction does not need the train set.
`RidgeArousal().fit("data/x_train_final.csv", "data/x_test_final.csv").save()` relearns everything
in a few minutes. The ridge uses an iterative solver, so a new fit may differ slightly in the last
decimals.

## Results

### Leaderboard (Lin's CCC)

| | valence | arousal |
|---|---|---|
| organisers' NRC median (baseline) | 0.32 | 0.09 |
| lexicon method | **0.58** | 0.41 |
| ridge method | 0.45 | |
| ridge method, weight 1 on "!" | | 0.58 |
| ridge method, weight 3 on "!" | | **0.66** |

The submission uses the best of each column. The ridge valence model was an earlier version of
`ridge_method/` applied to `nrc_V_mean`; it is not kept in this repository.

To be clear about how these numbers were reached: with no labels, the leaderboard was our only
feedback, and we used it. The weight of 3 on "!" was chosen between two submissions (0.58 with 1,
0.66 with 3), so the arousal score is partly tuned on the test set. The ridge valence scale was
also set from earlier scores. The lexicon method's weights were fixed in advance (all equal).

### Lexicon method

The lexicon method scored 0.58 for valence and 0.41 for arousal on the leaderboard. We also checked
it in two ways that need no labels.

On the 360 annotated speeches (see the warning below about who annotated them), each valence family
on its own does about as well as `nrc_V_mean`. Their average does twice as well, because their errors
are different: the lexical family is good in English and weak in French, while stance and conflict
work the other way round.

| valence (Spearman) | all | English | French |
|---|---|---|---|
| nrc_V_mean (organisers) | 0.28 | 0.38 | 0.12 |
| position (stance) | 0.21 | 0.20 | 0.34 |
| lexical (NRC words) | 0.29 | 0.42 | 0.17 |
| embedding (GloVe axis) | 0.29 | 0.37 | 0.18 |
| conflict (minus arousal) | 0.25 | 0.10 | 0.36 |
| **valence = mean of the four** | **0.55** | **0.51** | **0.57** |

The arousal index of the same model reaches 0.62, against 0.10 for `nrc_A_mean`.

The second check uses the Assemblée nationale transcripts. The stenographers note audience
reactions in brackets: "(Applaudissements)", "(Rires)", "(Protestations)". We remove these notes
before computing any feature and see whether the scores can still tell the groups apart (AUC,
0.5 = chance). There are 786 speeches followed by applause, 496 by laughter, 627 by protests, and a
random sample of 5,000 with no reaction.

| | nrc mean | lexicon method |
|---|---|---|
| arousal: any reaction vs none | 0.61 | 0.65 |
| arousal: protest vs none | 0.60 | 0.68 |
| valence: laughter vs protest | 0.57 | 0.58 |

Arousal does better than the lexicon average. Valence hardly does, which is not surprising: laughter
in parliament is often mocking, so it is not a clean "positive" group.

### Both methods on the annotated speeches

Annotated speeches (Spearman, 360 test speeches, `python final/evaluate.py`):

| score | gold | gold2 | gold3 | all |
|---|---|---|---|---|
| nrc_V_mean | 0.36 | 0.10 | 0.32 | 0.28 |
| valence, lexicon method | 0.59 | 0.51 | 0.49 | **0.55** |
| nrc_A_mean | 0.10 | 0.11 | 0.08 | 0.10 |
| arousal, lexicon method | 0.67 | 0.60 | 0.55 | **0.62** |
| arousal, ridge method | 0.31 | 0.39 | 0.27 | 0.31 |

A word of caution about these annotations: they were made by an LLM (Claude), reading each speech
blind on 1-5 scales, not by people. `gold` was looked at while designing the features; `gold2` and
`gold3` were annotated after the design was frozen, so they are the fairer test. The two sources
disagree on arousal: the ridge wins on the leaderboard (0.66 against 0.41), the lexicon index wins
on the annotations (0.62 against 0.31).
We submit the ridge because the leaderboard measures the actual target.

## Limits

- Transcripts lose most of the voice, so arousal is hard to read from text (Cochrane et al. 2022).
  Exclamation marks do most of the work.
- The French side of the lexicon method relies on a translated lexicon and on the organisers'
  English-translation columns. It is weaker than the English side.
- The 0-1 scale of the lexicon method (0.5 + 0.1 z) is arbitrary. CCC penalises a wrong mean and
  spread, so the 0.58 for valence could probably go up with a better-calibrated scale.
- The NRC lexicons are free for research and non-commercial use only. See their own terms before
  any other use.

## References

- Mohammad (2018, 2025), NRC Valence, Arousal and Dominance Lexicon.
- Hutto & Gilbert (2014), VADER: a parsimonious rule-based model for sentiment analysis.
- Rheault, Beelen, Cochrane & Hirst (2016), Measuring emotion in parliamentary debates, PLOS ONE.
- Cochrane, Rheault, Godbout, Whyte, Wong & Borwein (2022), The automatic analysis of emotion in political speech based on transcripts, Political Communication.
- Proksch, Lowe, Wäckerle & Soroka (2019), Multilingual sentiment analysis: a new approach to measuring conflict in legislative speeches, Legislative Studies Quarterly.
- Gennaro & Ash (2022), Emotion and reason in political language, The Economic Journal.
- Dawes (1979), The robust beauty of improper linear models, American Psychologist.
