"""Kiểm tra hồi quy bằng python -m unittest -v test_v7."""
import unittest
from unittest.mock import patch
import numpy as np
import config as C
import dsp
import evaluate
import rq5
from common import macro_f1


class TestV7(unittest.TestCase):
    def test_mix_rms_and_snr(self):
        noise = np.random.default_rng(2026).normal(size=100000)
        start = np.random.default_rng(7).integers(0, len(noise) - C.CLIP - C.LEAD)
        segment = noise[start + C.LEAD:start + C.LEAD + C.CLIP]
        for amplitude in (.01, .8):
            x = amplitude * np.sin(2 * np.pi * 400 * np.arange(C.CLIP) / C.FS)
            for snr in C.SNRS:
                mixed, rms = dsp.mix(x, noise, snr, np.random.default_rng(7))
                speech_gain, noise_gain = np.linalg.lstsq(
                    np.column_stack((x, segment)), mixed[C.LEAD:], rcond=None)[0]
                self.assertAlmostEqual(rms, np.sqrt(np.mean((segment * noise_gain) ** 2)))
                self.assertAlmostEqual(10 * np.log10(dsp.speech_power(x * speech_gain) / rms**2), snr)
                self.assertLessEqual(np.max(abs(mixed)), C.PEAK_MAX + 1e-12)
                if amplitude == .8 and snr == -5:
                    self.assertLess(speech_gain, 1)

    def test_silence_and_invalid_noise(self):
        x = np.zeros(C.CLIP)
        noise = np.ones(C.CLIP + C.LEAD)
        mixed, rms = dsp.mix(x, noise, 0, np.random.default_rng(1), gain=2)
        self.assertAlmostEqual(rms, np.sqrt(np.mean(mixed[C.LEAD:] ** 2)))
        for bad in (noise[:-1], noise * 0):
            with self.assertRaises(ValueError):
                dsp.mix(x, bad, 0, np.random.default_rng(1))

    def test_paired_bootstrap_matches_direct_resampling(self):
        y = np.array([0, 1, 0, 1, 7, 7])
        pred = np.array([0, 0, 1, 1, 7, 0])
        speakers = ["a", "a", "b", "b", "sil", "sil"]
        draws = evaluate.bootstrap_f1(y, [pred, y, pred], speakers, n=30)
        groups = [[4], [5], [0, 1], [2, 3]]
        expected = []
        for w in np.random.default_rng(0).multinomial(4, [.25] * 4, size=30):
            idx = [i for group, count in zip(groups, w) for i in group * int(count)]
            expected.append(macro_f1(y[idx], pred[idx]))
        np.testing.assert_allclose(draws[0], expected)
        np.testing.assert_array_equal(draws[0], draws[2])
        self.assertTrue(np.all(draws[1] >= draws[0]))

    def test_control_seed_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate.main(models={1: None}, controls={2: None})

    def test_reject_legacy_predictions(self):
        with patch("rq5.np.load") as load:
            load.return_value.__enter__.return_value = {"y": np.array([1])}
            with self.assertRaises(SystemExit):
                rq5.main()
