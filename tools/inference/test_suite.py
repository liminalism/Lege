"""Negative controls for the parity checks. Run with unittest discover -s tools/inference."""
import unittest
import numpy as np

from suite import compare, compare_regions


class Controls(unittest.TestCase):
    def test_layout(self):
        figure = (4, .93, [10, 10, 350, 180])
        for change in ([], [(4, .91, figure[2])], [(4, .93, [11, 24, 360, 190])],
                       [(5, .93, figure[2])], [figure, figure]):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_regions([figure], change)

    def test_masks(self):
        y = np.array([.025, .89], dtype=np.float32)
        for change in (1-y, None, y[:1], y.astype(np.float16), y*np.nan):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare("tile", {"mask": y}, {} if change is None else {"mask": change})
        near = np.array([.5], dtype=np.float32)
        metrics = compare("tile", {"mask": near}, {"mask": near+1e-6})
        self.assertEqual(metrics["0.5"], [0])

    def test_ctc(self):
        a = np.array([[.501, .5011]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "CTC winner"):
            compare("rec", {"logits": a}, {"logits": a[:, ::-1]})
