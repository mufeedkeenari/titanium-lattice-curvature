import unittest

import numpy as np

from study import compare_maps


class SectionComparisonTests(unittest.TestCase):
    def test_pairing_precedes_ratios_and_top_tenth_selection(self):
        full = np.arange(1.0, 12.0)
        planar = np.array([.1, 1.6, 1.8, 1.6, 1.5, 1.2, .7, .8, 4.5, 2., 100.])
        # The last pixel does not have a valid pair. Among the ten remaining
        # pixels, 3D ranks the last highest while 2D ranks the penultimate highest.
        valid = np.arange(11) < 10
        result = compare_maps(full, planar, valid)
        self.assertEqual(result["matched_pixels"], 10)
        self.assertAlmostEqual(result["pixel_ratio_median"], .25)
        self.assertEqual(result["high_3d_pixels"], 1)
        self.assertEqual(result["high_planar_pixels"], 1)
        self.assertEqual(result["high_in_both"], 0)
