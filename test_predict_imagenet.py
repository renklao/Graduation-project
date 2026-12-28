"""演示页联合重构回归测试。使用本地预训练权重，缺失时跳过。"""
import base64
import csv
import json
import unittest
from collections import Counter
from unittest.mock import patch

import torch

import predict_imagenet as demo
import train_reconstruction_v2 as training


@unittest.skipUnless((training.OUT.parent / "reconstruction_comparison.csv").exists(),
                     "尚未生成新版评价记录")
class RetrainingTest(unittest.TestCase):
    def test_no_fallback_to_legacy_weights(self):
        with patch.object(demo, "RECON_DIR", training.OUT / "missing"):
            self.assertIsNone(demo._decoder_directory("auto"))
            with self.assertRaises(ValueError):
                demo._decoder_directory("v2")

    def test_split_is_balanced_and_disjoint(self):
        with (training.OUT / "train_samples.csv").open(encoding="utf-8-sig") as f:
            manifest = list(csv.DictReader(f))
        self.assertEqual(len({r["image"] for r in manifest}), 5400)
        self.assertTrue(all(r["image"].startswith("train/") for r in manifest))
        for part, count in (("fit", 25), ("holdout", 2)):
            labels = Counter(r["imagenet1k"] for r in manifest if r["partition"] == part)
            self.assertEqual(sorted(labels.values()), [count] * 200)

    @unittest.skipUnless((training.OUT / "decoder_clean.pt").is_file(), "需要本地 V2 权重")
    def test_selected_weights_and_versions(self):
        with self.assertRaises(ValueError):
            demo._decoder_directory("v1")
        self.assertEqual(demo._decoder_directory("auto"), training.OUT.parent)
        self.assertEqual(demo._decoder_directory("v2"), training.OUT.parent)
        plan = json.loads((training.OUT / "plan.json").read_text(encoding="utf-8"))
        for kind, alpha in training.CONDITIONS:
            path = training.checkpoint_path(kind, alpha)
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            cfg = ckpt["config"]
            self.assertTrue(all(cfg[k] == v for k, v in plan.items()))
            self.assertEqual((cfg["noise"], cfg["alpha"]), (kind, alpha))
            self.assertEqual(len(ckpt["history"]), plan["epochs"])
            best = max(ckpt["history"], key=lambda r: r["holdout_ssim"])
            self.assertEqual(cfg["best_epoch"], best["epoch"])
            self.assertEqual(cfg["best_holdout_ssim"], best["holdout_ssim"])
            self.assertTrue(all(torch.isfinite(v).all() for v in ckpt["model"].values()))

    def test_summary_matches_demo(self):
        data = demo._load_comparison(training.OUT.parent)
        self.assertEqual(len(data["rows"]), 25)
        with (training.OUT.parent / "tradeoff/summary.csv").open(encoding="utf-8-sig") as f:
            summary = list(csv.DictReader(f))
        for row, ref in zip(data["rows"], summary, strict=True):
            self.assertEqual(row["noise"], ref["noise_type"])
            self.assertEqual(row["alpha"], float(ref["alpha"]))
            self.assertAlmostEqual(row["mean_ssim"], float(ref["ssim"]))


@unittest.skipUnless(demo.EXAMPLE.is_file() and demo.DECODER_PATH.is_file(),
                     "需要验证样图与本地解码器")
class ReconstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = demo.InferenceEngine(torch.device("cpu"))
        cls.image = "data:image/jpeg;base64," + base64.b64encode(demo.EXAMPLE.read_bytes()).decode()

    def predict(self, **options):
        payload = dict(image=self.image, noise="channel_gaussian", alpha=.4, seed=0,
                       feature_std=.26865, decoder="auto")
        return self.engine.predict({**payload, **options})["reconstruction"]

    def test_same_observation_and_fixed_baseline(self):
        if ("channel_gaussian", .4) not in self.engine.matched_paths:
            self.skipTest("缺少通道高斯 0.40 权重")
        baseline = self.predict(noise="clean", alpha=0)
        control = self.predict(decoder="clean")
        match, _ = self.engine._get_decoder("match:channel_gaussian:0.400")
        seen = []

        def record_input(module, inputs):
            seen.append(inputs[0])

        with self.engine.split.cloud.register_forward_pre_hook(record_input), \
                self.engine.decoder.register_forward_pre_hook(record_input), \
                match.register_forward_pre_hook(record_input), \
                patch.object(demo, "add_feature_noise", wraps=demo.add_feature_noise) as perturb:
            both = self.predict()
        perturb.assert_called_once()
        self.assertEqual(len(seen), 5)
        self.assertIs(seen[0], seen[2])
        self.assertIs(seen[1], seen[3])
        self.assertIs(seen[1], seen[4])
        for key in ("clean", "ssim_clean", "psnr_clean_db"):
            self.assertEqual(both[key], baseline[key])
        self.assertEqual(both["non_matched"], control["non_matched"])
        self.assertEqual(both["matched"]["image"], both["noisy"])
        self.assertEqual(both["condition"], "matched")
        self.assertNotEqual(both["matched"]["image"], both["non_matched"]["image"])

    def test_no_noise_and_missing_match(self):
        zero = self.predict(alpha=0)
        self.assertEqual(zero["clean"], zero["noisy"])
        self.assertIsNone(zero["matched"])
        self.assertIsNone(zero["non_matched"])
        for options in (dict(alpha=.1), dict(feature_std=1.0), dict(alpha=.4001)):
            result = self.predict(decoder="match", **options)
            self.assertIsNone(result["matched"])
            self.assertTrue(result["decoder_fallback"])
            self.assertEqual(result["decoder_id"], "clean")
            self.assertEqual(result["noisy"], result["non_matched"]["image"])
        with patch.dict(self.engine.matched_paths, clear=True):
            self.assertIsNone(self.predict()["matched"])

    def test_every_available_checkpoint(self):
        scale = self.engine.config()["feature_std"]
        for noise, alpha in self.engine.matched_paths:
            with self.subTest(noise=noise, alpha=alpha):
                result = self.predict(noise=noise, alpha=alpha, feature_std=scale)
                self.assertEqual(result["decoder_id"], self.engine._decoder_id(noise, alpha))
                self.assertIsNotNone(result["matched"])


if __name__ == "__main__":
    unittest.main()
