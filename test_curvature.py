"""Checks for orientation conventions, incomplete stencils, and planar observability."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from curvature import analyze_section, analyze_volume, density_maps, nye_tensor


class CurvatureTests(unittest.TestCase):
    def test_linear_rotation_and_grain_boundary(self):
        shape = (5, 4, 3)
        i, j, k = np.indices(shape)
        # The archive convention uses R_center R_neighbour^T. Decreasing
        # orientation angle along a positive step gives positive curvature.
        angles = -(100 * i - 200 * j + 300 * k) * 1e-6
        angles[i >= 2] += 0.2
        matrices = Rotation.from_euler("z", angles.reshape(-1, 1)).as_matrix().reshape(*shape, 3, 3)
        # A common right rotation changes the orientation reference frame.
        matrices = matrices @ Rotation.from_rotvec([0.3, -0.1, 0.5]).as_matrix()
        fields = analyze_volume(matrices)
        self.assertTrue(fields["common"].all())
        full = fields["curvature_3d"]
        self.assertEqual(full.shape, (*shape, 3, 3))
        np.testing.assert_allclose(full[..., :2, :], 0, atol=2e-8)
        for axis, derivative in enumerate((100, -200, 300)):
            np.testing.assert_allclose(full[..., 2, axis], derivative, atol=2e-8)
        np.testing.assert_allclose(fields["curvature_2d"], full[..., :2], atol=2e-8)

    def test_no_depth_support_still_allows_planar_fit(self):
        matrices = np.full((3, 3, 3, 3, 3), np.nan)
        matrices[:, :, 1] = np.eye(3)
        fields = analyze_section(matrices, 1)
        self.assertFalse(fields["common"].any())
        self.assertTrue(np.isnan(fields["density_3d"]).all())
        np.testing.assert_array_equal(fields["curvature_2d"], 0)
        np.testing.assert_array_equal(fields["density_lower_bound"], 0)

    def test_sharp_bound_is_attained_by_a_completion(self):
        planar = np.array([[3.0, 1.0], [-2.0, -1.0], [4.0, 5.0]])
        # G33 between -G11 and -G22 minimizes |G11+G33| + |G22+G33|.
        completed = np.column_stack((planar, [0.0, 0.0, -0.5]))
        fields = density_maps(completed, planar, burgers_m=1.0)
        physical_entries = np.array([[1.5, -2.0, 4.0], [1.0, -2.5, 5.0], [0.0, 0.0, -2.0]])
        np.testing.assert_allclose(nye_tensor(completed), physical_entries)
        self.assertEqual(fields["density_five"], 14.0)
        self.assertEqual(fields["density_lower_bound"], 18.0)
        self.assertEqual(fields["density_3d"], fields["density_lower_bound"])

        # Equal diagonal signs leave a strictly nonzero gap to zero-filling.
        planar[1, 1] = 1.0
        completed = np.column_stack((planar, [0.0, 0.0, -2.0]))
        fields = density_maps(completed, planar, burgers_m=1.0)
        self.assertGreater(fields["density_zero_fill"], fields["density_lower_bound"])
        self.assertEqual(fields["density_lower_bound"], fields["density_3d"])


if __name__ == "__main__":
    unittest.main()
