"""Unit tests for adaptive GPU layer scheduling."""

import tempfile
from pathlib import Path
import unittest

import pandas as pd

from scheduler.gpu_scheduler import (
    GPUScheduler,
    choose_gpu_layers,
    classify_strategy,
    estimate_vram_per_layer_mb,
)


class TestChooseGpuLayers(unittest.TestCase):
    def test_zero_when_below_safety_margin(self) -> None:
        self.assertEqual(choose_gpu_layers(free_vram_mb=500, estimated_vram_per_layer_mb=75), 0)
        self.assertEqual(choose_gpu_layers(free_vram_mb=600, estimated_vram_per_layer_mb=75), 0)

    def test_computes_layers_and_respects_max(self) -> None:
        # 3600 - 600 = 3000 usable -> 3000 / 75 = 40 -> capped at 36
        self.assertEqual(
            choose_gpu_layers(free_vram_mb=3600, estimated_vram_per_layer_mb=75, max_layers=36),
            36,
        )
        # 2100 - 600 = 1500 usable -> 1500 / 75 = 20
        self.assertEqual(
            choose_gpu_layers(free_vram_mb=2100, estimated_vram_per_layer_mb=75, max_layers=36),
            20,
        )

    def test_invalid_layer_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            choose_gpu_layers(free_vram_mb=3000, estimated_vram_per_layer_mb=0)


class TestGPUScheduler(unittest.TestCase):
    def test_classify_strategy(self) -> None:
        self.assertEqual(classify_strategy(0, 36), "cpu")
        self.assertEqual(classify_strategy(16, 36), "hybrid")
        self.assertEqual(classify_strategy(32, 36), "gpu-heavy")

    def test_empirical_selection_prefers_fastest_fitting_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "results.csv"
            df = pd.DataFrame(
                [
                    {"gpu_layers": 0, "gen_tok_s": 12.0, "peak_vram_mb": 200.0, "status": "ok"},
                    {"gpu_layers": 16, "gen_tok_s": 28.5, "peak_vram_mb": 2100.0, "status": "ok"},
                    {"gpu_layers": 24, "gen_tok_s": 35.0, "peak_vram_mb": 3100.0, "status": "ok"},
                    {"gpu_layers": 99, "gen_tok_s": 0.0, "peak_vram_mb": 4050.0, "status": "oom"},
                ]
            )
            df.to_csv(csv_path, index=False)

            scheduler = GPUScheduler(safety_margin_mb=600.0)
            # With 3900 MiB free (budget 3600 MiB), 24 layers fits and is fastest.
            d_high = scheduler.recommend(free_vram_mb=3900.0, results_csv=csv_path)
            self.assertEqual(d_high.gpu_layers, 24)

            # With 2500 MiB free (budget 2200 MiB), 24 layers exceeds budget -> picks 16.
            d_mid = scheduler.recommend(free_vram_mb=2500.0, results_csv=csv_path)
            self.assertEqual(d_mid.gpu_layers, 16)

    def test_model_aware_estimator_differentiates_3b_and_7b(self) -> None:
        per_layer_3b, layers_3b = estimate_vram_per_layer_mb(1976.0)
        per_layer_7b, layers_7b = estimate_vram_per_layer_mb(4792.0)

        self.assertEqual(layers_3b, 36)
        self.assertEqual(layers_7b, 28)
        self.assertLess(per_layer_3b, 60.0)
        self.assertGreater(per_layer_7b, 140.0)

        # On 3900 MiB free VRAM (600 safety margin), 3B offloads all 36 layers,
        # while 7B offloads ~21 layers to avoid Shared GPU memory spillover.
        ngl_3b = choose_gpu_layers(3900.0, per_layer_3b, safety_margin_mb=600.0, max_layers=layers_3b)
        ngl_7b = choose_gpu_layers(3900.0, per_layer_7b, safety_margin_mb=600.0, max_layers=layers_7b)
        self.assertEqual(ngl_3b, 36)
        self.assertTrue(18 <= ngl_7b <= 24)


if __name__ == "__main__":
    unittest.main()
