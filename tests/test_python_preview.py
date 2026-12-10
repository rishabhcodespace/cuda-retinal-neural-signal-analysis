"""Unit checks for deterministic synthetic inputs and the CPU evidence preview."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from create_cpu_reference_evidence import cpu_reference  # noqa: E402
from generate_dataset import make_synthetic_signals  # noqa: E402


class SyntheticPreviewTests(unittest.TestCase):
    def test_generator_is_repeatable_and_finite(self) -> None:
        first, truth_first = make_synthetic_signals(100, 512, 1000.0, 42)
        second, truth_second = make_synthetic_signals(100, 512, 1000.0, 42)
        self.assertEqual(first.shape, (100, 512))
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.array_equal(truth_first, truth_second))
        self.assertTrue(np.isfinite(first).all())

    def test_cpu_preview_and_known_frequencies(self) -> None:
        raw, expected = make_synthetic_signals(100, 512, 1000.0, 42)
        processed, features, spectrum = cpu_reference(raw, 1000.0, 32, 9)
        self.assertEqual(processed.shape, raw.shape)
        self.assertEqual(features.shape, (100, 4))
        self.assertEqual(spectrum.shape, (100, 257))
        self.assertTrue(np.isfinite(processed).all())
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.isfinite(spectrum).all())
        tolerance = max(1000.0 / 512 * 1e-4, 1000.0 * 1e-6, 1e-5)
        self.assertTrue(np.all(np.abs(expected - features[:, 3]) <= tolerance))


if __name__ == "__main__":
    unittest.main()
