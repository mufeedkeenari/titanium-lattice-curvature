"""Read Guo and Britton's rotation field and published GND density maps."""

import numpy as np
from scipy.io import loadmat


# Convert the MATLAB grid order (X2, X1, X3) to the article's (X1, X2, X3).
MAT_GRID = (194, 23, 31)


def load_rotations(mat_path):
    """Return proper rotation matrices indexed by (X1, X2, X3), with missing voxels NaN."""
    cells = loadmat(mat_path, variable_names=["Lattice_Rotation"])["Lattice_Rotation"]
    if cells.shape != MAT_GRID:
        raise ValueError(f"Unexpected Lattice_Rotation grid: {cells.shape}")
    # Preserve MATLAB cell coordinates while unpacking the 3-by-3 value at each voxel.
    matrices = np.stack(cells.ravel(order="C")).reshape(*MAT_GRID, 3, 3)
    rotations = matrices.swapaxes(0, 1)
    finite = np.isfinite(rotations).all(axis=(-2, -1))
    measured = rotations[finite]
    orthogonality_error = np.abs(measured @ measured.swapaxes(-1, -2) - np.eye(3))
    valid = np.zeros_like(finite)
    valid[finite] = (
        (np.abs(np.linalg.det(measured) - 1) < 0.001)
        & (np.max(orthogonality_error, axis=(-2, -1)) < 0.001)
    )
    rotations[~valid] = np.nan
    return rotations


def load_published_densities(mat_path):
    """Return deposited total GND densities (2D, 3D), in m⁻², preserving zeros and NaNs.

    Both arrays follow the rotation grid (X1, X2, X3). Use them to compare the
    reconstructed curvature with the authors' density analysis of the same specimen.
    """
    names = ("GND_total_2D", "GND_total_3D")
    data = loadmat(mat_path, variable_names=names)
    totals = []
    for name in names:
        slices = data[name]
        if slices.shape != (1, MAT_GRID[2]) or any(s.shape != MAT_GRID[:2] for s in slices[0]):
            raise ValueError(f"Unexpected section dimensions in {name}")
        totals.append(np.stack([section.T for section in slices[0]], axis=2))
    return totals[0], totals[1]
