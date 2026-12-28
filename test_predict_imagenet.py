"""演示页联合重构回归测试。使用本地预训练权重，缺失时跳过。"""
import base64
import unittest
from unittest.mock import patch

import torch

import predict_imagenet as demo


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
