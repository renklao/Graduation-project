"""候选集与原始 1000 类编号、阈值和实验记录的一致性检查。"""
import json
import unittest

import torch

from evaluate_candidates import BASE, OUT, V2, read_csv, summarize, top1_pair
from predict_imagenet import InferenceEngine
from tiny_imagenet_data import tiny_candidate_ids


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = json.loads((BASE / "feature_std.json").read_text(encoding="utf-8"))["wnid_to_imagenet1k"]
        cls.ids = torch.tensor(tiny_candidate_ids(cls.mapping))

    def test_original_indices_and_renormalization(self):
        outside = min(set(range(1000)) - set(self.ids.tolist()))
        logits = torch.zeros(2, 1000)
        logits[:, self.ids[-1]] = 4
        logits[0, outside] = 7
        logits[1, self.ids[-2]] = 4
        full, tiny = top1_pair(logits, self.ids)
        self.assertEqual(full.tolist(), [outside, self.ids[-2].item()])
        self.assertEqual(tiny.tolist(), self.ids[-2:].flip(0).tolist())
        engine = InferenceEngine.__new__(InferenceEngine)
        engine.tiny_ids, engine.categories = self.ids, list(range(1000))
        for i in range(2):
            items = engine._topk(logits[i], 200, 200)
            self.assertEqual(items[0]["index"], tiny[i].item())
            self.assertEqual({r["index"] for r in items}, set(self.ids.tolist()))
            self.assertAlmostEqual(sum(r["score"] for r in items), 1, places=5)
            self.assertEqual(engine._topk(logits[i], 1)[0]["index"], full[i].item())

    def test_reject_bad_mapping(self):
        bad = self.mapping.copy()
        a, b = list(bad)[:2]
        bad[a], bad[b] = bad[b], bad[a]
        with self.assertRaises(ValueError):
            tiny_candidate_ids(bad)

    def test_each_threshold_uses_own_baseline(self):
        def row(k, a, full, tiny):
            return dict(dataset="fixed", samples=1000, noise_type=k, alpha=a,
                        run_id=k, top1_1000_pct=full, top1_200_pct=tiny)
        result = summarize([row("clean", 0, 24.7, 47.5), row("gaussian", .4, 22.6, 45.5)])
        self.assertFalse(result[1]["eligible_1000"])
        self.assertTrue(result[1]["eligible_200"])

    def test_saved_runs(self):
        rows = read_csv(OUT / "runs.csv")
        self.assertEqual(len({(r["dataset"], r["run_id"]) for r in rows}), 92)
        self.assertEqual(read_csv(OUT / "fixed_samples.csv"), read_csv(V2 / "samples.csv"))
        for r in rows:
            self.assertLessEqual(int(r["correct_1000"]), int(r["correct_200"]))
            self.assertLessEqual(int(r["correct_200"]) - int(r["correct_1000"]), int(r["outside_200"]))
        baseline = {r["dataset"]: int(r["correct_200"]) for r in rows if r["run_id"] == "clean"}
        self.assertEqual(baseline, {"full": 4750, "fixed": 475})
        paired = read_csv(OUT / "fixed_tradeoff.csv")
        for r, original in zip(paired, read_csv(V2 / "summary.csv"), strict=True):
            for k in ("run_ids", "condition", "ssim", "psnr_db"):
                self.assertEqual(r[k], original[k])


if __name__ == "__main__":
    unittest.main()
