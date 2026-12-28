"""第十一阶段数据回归检查。仅使用标准库，无需模型权重或 GPU。"""
import json
import unittest

from analyze_tradeoff import OUT, read_csv, summarize, validate, within_limit


class TradeoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))
        cls.runs = read_csv("runs.csv")

    def test_threshold_includes_boundary_without_rounding(self):
        self.assertTrue(within_limit(2.0))
        self.assertFalse(within_limit(2.0001))
        self.assertTrue(within_limit(-0.1))

    def test_incomplete_or_corrupt_records(self):
        for rows in (self.runs[:-1], self.runs + self.runs[:1],
                     [dict(self.runs[0], noise_mse="1"), *self.runs[1:]]):
            with self.assertRaises(ValueError):
                validate(rows, self.meta)

    def test_tables_match_observations(self):
        validate(self.runs, self.meta)
        rows = summarize(self.runs)
        self.assertEqual(len(rows), 25)
        for name, expected in (("summary.csv", rows),
                               ("eligible.csv", [r for r in rows if r["eligible"]])):
            saved = read_csv(name)
            self.assertEqual(len(expected), len(saved))
            for item, actual in zip(expected, saved):
                for field, value in item.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(actual[field]), places=12)
                    else:
                        self.assertEqual("" if value is None else str(value), actual[field])

    def test_v2_checkpoint_references(self):
        self.assertEqual(self.meta["decoder_version"], "v2")
        self.assertEqual({r["decoder"] for r in self.runs}, set(self.meta["decoder_sha256"]))
        for row in self.runs:
            if row["condition"] == "matched":
                expected = f"decoder_match_{row['noise_type']}_a{float(row['alpha']):.3f}.pt"
            else:
                expected = "decoder_clean.pt"
            self.assertEqual(row["decoder"], expected)


if __name__ == "__main__":
    unittest.main()
