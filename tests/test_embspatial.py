import unittest

from src.configs.config import ExperimentConfig
from src.embspatial.metrics import calculate_metrics, parse_choice, parse_relation, score_sft_prediction
from src.metrics.metrics import calculate_spatial_metrics
from src.embspatial.state import record_epoch


class EmbSpatialMetricsTests(unittest.TestCase):
    options = ["chair", "table", "cabinet", "door"]

    def test_choice_parsing_without_answer_leakage(self):
        for output, expected in [("A", 0), ("(b)", 1), ("Answer: C", 2),
                                 ("D. door", 3), ("The answer is the chair.", 0),
                                 ("", None), ("A or B", None), ("Answer: A or B", None),
                                 ("Answer: A. The table.", None), ("chair and door", None),
                                 ("not option A", None), ("a strange object", None)]:
            with self.subTest(output=output):
                self.assertEqual(parse_choice(output, self.options), expected)
        self.assertEqual(parse_choice("The answer is a table.", self.options), 1)
        self.assertIsNone(parse_choice("Answer: A or (B)", self.options))

    def test_hand_calculated_metrics_and_axis_denominators(self):
        rows = []
        for i, (gold, output, relation) in enumerate(zip(
                [0, 1, 2, 3, 0, 1], ["A", "A", "C", "", "B", "B"],
                ["left", "right", "close", "far", "above", "under"])):
            rows.append({"id": str(i), "gold_choice": gold, "raw_output": output,
                         "options": self.options, "relation": relation, "result": 1,
                         "correct": True, "pred_choice": gold})
        result = calculate_metrics(rows)
        for key in ("P", "R", "F1", "Acc", "Acc_horizon", "Acc_depth", "Acc_vertical"):
            self.assertAlmostEqual(result[key], 0.5)
        self.assertEqual(result["n_invalid"], 1)
        self.assertEqual(result["group_support"], {"horizon": 2, "depth": 2, "vertical": 2})

    def test_flexible_choice_paraphrases_and_rejections(self):
        options = ["The cabinet is right of the bag.", "The cabinet is beneath the bag.",
                   "The cabinet is left of the bag.", "The cabinet is above the bag."]
        for output, expected in [("right", 0), ("to the right of", 0),
                                 ("The cabinet is below the bag.", 1),
                                 ("I choose B", 1), ("I select option B", 1),
                                 ("B, not A", 1), ("not B", None),
                                 ("A is not correct", None), ("B. right", None),
                                 ("perhaps B", None), ("left or right", None),
                                 ("The bag is right of the cabinet.", None),
                                 ("Answer: A. The cabinet is below the bag.", None),
                                 ("yes", None), ("0", None)]:
            with self.subTest(output=output):
                self.assertEqual(parse_choice(output, options), expected)
        names = ["toilet", "toilet paper", "cabinet", "sink"]
        self.assertEqual(parse_choice("toilet paper", names), 1)
        self.assertEqual(parse_choice("The answer is the toilet paper.", names), 1)
        self.assertIsNone(parse_choice("toilet paper or sink", names))
        ambiguous = ["The chair is above the table.", "The lamp is above the door.", "under", "left"]
        self.assertIsNone(parse_choice("above", ambiguous))

    def test_harmonic_macro_f1_is_explicit(self):
        rows = [{"id": str(i), "gold_choice": i, "raw_output": "A",
                 "options": self.options, "relation": "left"} for i in range(4)]
        metrics = calculate_metrics(rows)
        self.assertEqual(metrics["P"], 1 / 16)
        self.assertEqual(metrics["R"], 1 / 4)
        self.assertAlmostEqual(metrics["F1"], 0.1)
        self.assertIsNone(metrics["Acc_depth"])

    def test_relation_parser_ambiguity_and_no_front_depth_mapping(self):
        for output, expected in [("The chair is right of the table.", "right"),
                                 ("The chair is beneath the table.", "under"),
                                 ("The basket is closest to you.", "close"),
                                 ("The door is farther away.", "far"),
                                 ("on top of", "above"), ("left or right", None),
                                 ("not above", None), ("in front of", None), ("", None)]:
            self.assertEqual(parse_relation(output), expected)

    def test_existing_spatialmqa_configuration_and_metrics(self):
        config = ExperimentConfig.from_yaml("src/configs/train_blip.yaml")
        self.assertEqual(config.dataset.name, "spatialmqa")
        metrics = calculate_spatial_metrics([{"answer": "left of", "output": "left of"}])
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_depth_sft_uses_object_answers_not_question_relation(self):
        item = {"relation": "close", "answer": "pot",
                "objects": [{"name": "pot"}, {"name": "cabinet"}]}
        self.assertEqual(score_sft_prediction(item, "pot"), (True, False))
        self.assertEqual(score_sft_prediction(item, "The pot is closest."), (True, False))
        self.assertEqual(score_sft_prediction(item, "cabinet"), (False, False))
        self.assertEqual(score_sft_prediction(item, "close"), (False, True))
        self.assertEqual(score_sft_prediction(item, "pot or cabinet"), (False, True))
        self.assertEqual(score_sft_prediction(item, "not pot"), (False, True))

    def test_zero_first_checkpoint_ties_patience_and_resumed_state(self):
        import json
        state = {"best_dev_accuracy": -1, "bad_epochs": 0, "history": []}
        self.assertTrue(record_epoch(state, {"epoch": 1, "dev_accuracy": 0.0}, 30, 10))
        self.assertEqual(state["best_epoch"], 1)
        state = json.loads(json.dumps(state))
        for epoch in range(2, 12):
            self.assertFalse(record_epoch(state, {"epoch": epoch, "dev_accuracy": 0.0}, 30, 10))
            self.assertEqual(state["complete"], epoch == 11)
        self.assertEqual(state["best_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
