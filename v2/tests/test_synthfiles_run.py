"""Check helpers for the synthetic-file retrieval/generation step."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "v2"))


class AnswerMatchTest(unittest.TestCase):
    def test_answer_tokens_ignore_case_and_punctuation(self):
        from ragathome.synthfiles import answer_contains
        self.assertTrue(answer_contains("Total paid: 389,50 EUR.", "389.50 EUR"))
        self.assertTrue(answer_contains("La garantie finit le 14 mars 2031.", "14 mars 2031"))
        self.assertTrue(answer_contains("Change the filter every 6 months [1].", "every 6 months"))

    def test_answer_must_contain_all_expected_tokens(self):
        from ragathome.synthfiles import answer_contains
        self.assertFalse(answer_contains("The filter lasts 6 weeks.", "every 6 months"))
        self.assertFalse(answer_contains("", "14 mars 2031"))


if __name__ == "__main__":
    unittest.main()
