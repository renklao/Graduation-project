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

    def test_first_seed_reproduces_previous_reconstructions(self):
        # 第九、十阶段的参照记录只覆盖种子 11 和无噪基线。
        count = 0
        for row in self.runs:
            if row["seed"] not in ("", "11"):
                continue
            tag = f"{row['noise_type']}_a{float(row['alpha']):.3f}_s11"
            path = OUT.parent / "reconstruction" / f"{row['decoder'][:-3]}_eval_{tag}.json"
            previous = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(previous["samples"], int(row["samples"]))
            self.assertAlmostEqual(previous["mean_ssim"], float(row["ssim"]), delta=1e-6)
            self.assertAlmostEqual(previous["mean_psnr_db"], float(row["psnr_db"]), delta=1e-4)
            count += 1
        self.assertEqual(count, 25)


if __name__ == "__main__":
    unittest.main()
