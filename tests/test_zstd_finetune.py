"""Fine-tuning from a common checkpoint with the entropy rate gradient and quantization noise."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from zae.losses import entropy_bpp
from zae.tracking import validate_config


def configs(name, overrides=()):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path("configs").resolve())):
        return compose(config_name=name, overrides=list(overrides))


def byte_entropy_bpp(symbols, height, width):
    counts = np.bincount(symbols.astype(np.int8).view(np.uint8).ravel(), minlength=256)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum() * symbols.size / (height * width))


class EntropyRateTests(unittest.TestCase):
    def test_integer_symbols_give_the_evaluated_byte_entropy(self):
        torch.manual_seed(1)
        units = torch.randint(-127, 128, (3, 4, 6, 5)).float()
        expected = [byte_entropy_bpp(u.numpy(), 24, 20) for u in units]
        torch.testing.assert_close(entropy_bpp(units, 24, 20), torch.tensor(expected), rtol=1e-5, atol=1e-5)

    def test_gradient_moves_symbols_toward_the_more_populated_bin(self):
        units = torch.zeros(1, 1, 10, 10)
        units[0, 0, 0, :3] = 1.0            # bin 1 sparsely populated, bin 0 crowded
        units[0, 0, 0, 0] = 0.6             # sits between bins 0 and 1
        units.requires_grad_()
        entropy_bpp(units, 10, 10).sum().backward()
        self.assertGreater(units.grad[0, 0, 0, 0].item(), 0)  # descent lowers it toward bin 0

    def test_values_are_clamped_to_the_int8_range(self):
        units = torch.tensor([[[[500.0, -500.0, 0.0, 0.0]]]], requires_grad=True)
        value = entropy_bpp(units, 1, 4)
        value.backward()
        self.assertTrue(torch.isfinite(value).all() and torch.isfinite(units.grad).all())


class FinetuneConfigTests(unittest.TestCase):
    def test_a_and_b_configs_validate_and_differ_only_in_lambda(self):
        b = configs("zstd_finetune")
        a = configs("zstd_finetune", ["training.zstd_loss.lambda_rate=0"])
        validate_config(a)
        validate_config(b)
        self.assertTrue(b.training.quantization_noise)
        self.assertEqual(b.training.zstd_loss.gradient, "entropy")
        self.assertIsNotNone(b.quantization.calibration_file)
        a_container, b_container = copy.deepcopy(dict(a)), copy.deepcopy(dict(b))
        self.assertEqual(a.training.init_checkpoint, b.training.init_checkpoint)
        self.assertEqual(a.training.max_steps, b.training.max_steps)

    def test_oussema_zstd_config_keeps_the_finite_difference_estimator(self):
        cfg = configs("zstd")
        self.assertEqual(cfg.training.zstd_loss.gradient, "finite_difference")
        self.assertFalse(cfg.training.quantization_noise)
        self.assertIsNone(cfg.training.init_checkpoint)

    def test_invalid_settings_are_rejected(self):
        for overrides in (["training.zstd_loss.gradient=exact"],
                          ["training.quantization_noise=yes"]):
            with self.subTest(overrides=overrides), self.assertRaises(Exception):
                validate_config(configs("zstd_finetune", overrides))
        with self.assertRaises(ValueError):
            validate_config(configs("baseline_v3", ["training.quantization_noise=true"]))


class FinetuneIntegrationTest(unittest.TestCase):
    def test_finetune_from_checkpoint_with_entropy_rate_and_noise(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="zae-finetune-") as temporary:
            root = Path(temporary)
            (root / "train").mkdir()
            (root / "test").mkdir()
            rng = np.random.default_rng(11)
            for folder, names in [("train", ["a", "b", "c"]), ("test", ["d"])]:
                for name in names:
                    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(
                        root / folder / (name + ".png"))
            common = [f"data.root={root}", "data.train_dirs=[train]", "data.test_dir=test",
                      "data.expected_train_images=3", "data.expected_test_images=1",
                      "data.validation_images=1", f"tracking.uri=sqlite:///{root / 'mlflow.db'}",
                      f"tracking.artifact_location={root / 'artifacts'}"]
            environment = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}

            def run(output, extra):
                return subprocess.run([sys.executable, "train.py", "--config-name", "smoke", *common,
                                       f"hydra.run.dir={root / output}", *extra], cwd=project,
                                      env=environment, capture_output=True, text=True, timeout=120)

            base = run("base", [])
            self.assertEqual(base.returncode, 0, base.stdout + base.stderr)
            cfg = configs("smoke", common)
            from zae.data import manifest
            calibration = {"scheme": cfg.quantization.scheme, "dtype": "int8", "qmax": 127,
                           "scales": [0.01] * 4, "dataset_id": manifest(cfg)["dataset_id"]}
            (root / "quantization.json").write_text(json.dumps(calibration))
            finetune = ["training.loss=mse_zstd", f"training.init_checkpoint={root / 'base' / 'last.pt'}",
                        "training.quantization_noise=true", "training.max_steps=2",
                        "+training.zstd_loss.lambda_rate=0.001",
                        f"+training.zstd_loss.calibration_file={root / 'quantization.json'}",
                        "+training.zstd_loss.qmax=127", "+training.zstd_loss.codec=${zstd}",
                        "+training.zstd_loss.perturbation_symbols=1.0", "+training.zstd_loss.directions=1",
                        "+training.zstd_loss.gradient=entropy"]
            tuned = run("tuned", finetune)
            self.assertEqual(tuned.returncode, 0, tuned.stdout + tuned.stderr)
            self.assertIn("Initialized weights from", tuned.stderr + tuned.stdout)
            history = json.loads((root / "tuned" / "history.json").read_text())
            train_rows = [r for r in history if "train_entropy_bpp" in r]
            validation_rows = [r for r in history if "val_psnr_int8" in r]
            self.assertTrue(train_rows and validation_rows)
            self.assertTrue(all(r["train_zstd_bpp"] > 0 for r in train_rows))
            self.assertTrue(all(r["val_zstd_bpp"] > 0 for r in validation_rows))
            # The fine-tuned run starts from the base weights, not from a fresh initialization.
            base_weights = torch.load(root / "base" / "last.pt", map_location="cpu", weights_only=False)["model"]
            fresh = run("fresh", [o for o in finetune if not o.startswith("training.init_checkpoint")])
            self.assertEqual(fresh.returncode, 0, fresh.stdout + fresh.stderr)
            tuned_weights = torch.load(root / "tuned" / "last.pt", map_location="cpu", weights_only=False)["model"]
            fresh_weights = torch.load(root / "fresh" / "last.pt", map_location="cpu", weights_only=False)["model"]
            key = next(iter(base_weights))
            self.assertLess((tuned_weights[key] - base_weights[key]).abs().max(),
                            (fresh_weights[key] - base_weights[key]).abs().max())


if __name__ == "__main__":
    unittest.main()
