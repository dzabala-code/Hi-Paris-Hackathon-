"""Checks of the text rules of the lexicon method, on sentences written by hand.

    python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lexicon_method.features import SpeechFeatures, tokenize  # noqa: E402


class TestLexiconRules(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sf = SpeechFeatures()

    def score(self, text, source="uk_commons"):
        df = pd.DataFrame({"clean_text": [text], "source": [source]})
        return self.sf.table(df).iloc[0]

    def test_tokenize_keeps_negation_and_elision(self):
        self.assertEqual(tokenize("We don't agree"), ["we", "do", "n't", "agree"])
        self.assertIn("n'", tokenize("Ce n'est pas bon"))

    def test_negation_flips_valence(self):
        self.assertGreater(self.score("This is a good result.")["V_lex_shrunk"], 0)
        self.assertLess(self.score("This is not a good result.")["V_lex_shrunk"], 0)

    def test_french_ne_pas(self):
        self.assertGreater(self.score("C'est une bonne idée.", "assemblee")["V_lex_shrunk"], 0)
        self.assertLess(self.score("Ce n'est pas une bonne idée.", "assemblee")["V_lex_shrunk"], 0)

    def test_but_gives_more_weight_to_the_second_clause(self):
        self.assertLess(self.score("The idea is interesting, but the bill is a disgrace.")["stance"], 0)
        self.assertGreater(self.score("The bill has flaws, but I warmly welcome it.")["stance"], 0)

    def test_stance_beats_topic(self):
        # "terrorism" is a very negative word, but the speaker approves
        self.assertGreater(self.score("I welcome the funding for counter-terrorism.")["stance"], 0)

    def test_procedure_is_skipped(self):
        row = self.score("L'amendement n° 12 est adopté.", "assemblee")
        self.assertEqual(row["procedural_share"], 1.0)
        self.assertEqual(row["V_lex_shrunk"], 0.0)

    def test_arousal_cues(self):
        calm = self.score("I beg to move that the Bill be now read a Second time.")
        loud = self.score("You have misled the House! Why?")
        self.assertGreater(loud["exclamation_share"], calm["exclamation_share"])
        self.assertGreater(loud["second_person"], calm["second_person"])


if __name__ == "__main__":
    unittest.main()
