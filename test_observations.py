import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from observations import load_published_densities, load_rotations


class ObservationGridTest(unittest.TestCase):
    def test_matlab_cells_and_maps_share_article_axes(self):
        grid = (3, 2, 2)
        rotations = np.empty(grid, dtype=object)
        for index in np.ndindex(grid):
            rotations[index] = np.eye(3)
        quarter_turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rotations[2, 1, 0] = quarter_turn
        rotations[1, 0, 1] = np.diag([1., 1., -1.])
        rotations[0, 1, 1] = np.full((3, 3), np.nan)

        planar, volume = (np.empty((1, 2), dtype=object) for _ in range(2))
        for z in range(2):
            planar[0, z] = np.arange(6.).reshape(3, 2) + 6*z
            volume[0, z] = -planar[0, z]
        volume[0, 1][0, 1] = np.nan
        with tempfile.TemporaryDirectory() as directory, patch("observations.MAT_GRID", grid):
            path = Path(directory) / "observations.mat"
            savemat(path, {"Lattice_Rotation": rotations, "GND_total_2D": planar, "GND_total_3D": volume})
            result = load_rotations(path)
            self.assertEqual(result.shape, (2, 3, 2, 3, 3))
            np.testing.assert_array_equal(result[1, 2, 0], quarter_turn)
            self.assertTrue(np.isnan(result[0, 1, 1]).all())
            self.assertTrue(np.isnan(result[1, 0, 1]).all())
            result_2d, result_3d = load_published_densities(path)
            for z in range(2):
                np.testing.assert_equal(result_2d[:, :, z], planar[0, z].T)
                np.testing.assert_equal(result_3d[:, :, z], volume[0, z].T)
