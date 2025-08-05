"""Tests for evaluation metrics."""

import unittest

from mmreason.metrics.accuracy import AccuracyMetric, extract_choice
from mmreason.metrics.multimodal_gain import MultimodalGainMetric
from mmreason.metrics.reasoning_depth import ReasoningDepthMetric


class TestExtractChoice(unittest.TestCase):
    def test_single_letter(self):
        self.assertEqual(extract_choice("A", 4), 0)
        self.assertEqual(extract_choice("B", 4), 1)
        self.assertEqual(extract_choice("D", 4), 3)

    def test_the_answer_is_pattern(self):
        self.assertEqual(extract_choice("The answer is B", 4), 1)
        self.assertEqual(extract_choice("the answer is C", 4), 2)

    def test_with_explanation(self):
        self.assertEqual(
            extract_choice("Based on the image, I can see... The answer is A", 4),
            0,
        )

    def test_first_char(self):
        self.assertEqual(extract_choice("C. The sky is blue", 4), 2)

    def test_invalid(self):
        self.assertIsNone(extract_choice("I'm not sure", 4))
        self.assertIsNone(extract_choice("", 4))


class TestAccuracyMetric(unittest.TestCase):
    def test_basic_accuracy(self):
        metric = AccuracyMetric()
        metric.update_with_categories(
            predictions=["A", "B", "C", "D"],
            references=[0, 1, 0, 3],
            categories=["vis", "vis", "aud", "aud"],
            num_choices=[4, 4, 4, 4],
        )
        results = metric.compute()
        self.assertAlmostEqual(results["accuracy"], 0.75)

    def test_empty(self):
        metric = AccuracyMetric()
        results = metric.compute()
        self.assertEqual(results["accuracy"], 0.0)


class TestMultimodalGain(unittest.TestCase):
    def test_positive_gain(self):
        metric = MultimodalGainMetric()
        metric.update_paired(
            mm_correct=[True, True, True, False],
            text_only_correct=[True, False, False, False],
        )
        results = metric.compute()
        self.assertGreater(results["multimodal_gain"], 0)

    def test_no_gain(self):
        metric = MultimodalGainMetric()
        metric.update_paired(
            mm_correct=[True, False],
            text_only_correct=[True, False],
        )
        results = metric.compute()
        self.assertAlmostEqual(results["multimodal_gain"], 0.0)


class TestReasoningDepth(unittest.TestCase):
    def test_depth_estimation(self):
        metric = ReasoningDepthMetric()
        metric.update_responses(
            responses=[
                "Because the object is red, therefore it must be A.",
                "A",
            ],
            correct=[True, True],
        )
        results = metric.compute()
        self.assertGreater(results["avg_reasoning_depth"], 0)


if __name__ == "__main__":
    unittest.main()
