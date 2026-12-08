"""Local lattice curvature and rotation-only dislocation density in titanium."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def _fit_section(rotations, section, dimensions, spacing_m, cutoff_rad):
    """Fit signed relative rotation vectors against physical displacements."""
    nx, ny, nz = rotations.shape[:3]
    offsets = np.array(list(product((-1, 0, 1), repeat=dimensions)))
    if dimensions == 2:
        offsets = np.column_stack((offsets, np.zeros(len(offsets), dtype=int)))
    centers = np.indices((nx, ny)).reshape(2, -1).T
    centers = np.column_stack((centers, np.full(nx * ny, section)))
    locations = centers[:, None, :] + offsets
    inside = np.all((locations >= 0) & (locations < (nx, ny, nz)), axis=2)
    i, j, k = np.clip(locations, 0, np.array([nx, ny, nz]) - 1).transpose(2, 0, 1)
    neighbours = rotations[i, j, k]
    central = rotations[:, :, section].reshape(nx * ny, 1, 3, 3)
    relative = central @ np.swapaxes(neighbours, -1, -2)
    valid = inside & np.isfinite(relative).all(axis=(-2, -1))
    rotation = np.zeros((nx * ny, len(offsets), 3))
    rotation[valid] = Rotation.from_matrix(relative[valid]).as_rotvec()
    valid &= np.linalg.norm(rotation, axis=2) < cutoff_rad

    # Fit an intercept at each voxel. Centering the retained offsets matters
    # whenever missing voxels, the volume edge, or a grain boundary truncate a stencil.
    delta = offsets[:, :dimensions]
    count = np.maximum(valid.sum(axis=1), 1)
    centroid = (valid @ delta) / count[:, None]
    design = (delta - centroid[:, None]) * valid[:, :, None]
    xt = np.swapaxes(design, 1, 2)
    gram = xt @ design
    rhs = xt @ rotation
    # Offsets are integer grid steps. A singular Gram matrix lacks at least
    # one independent spatial direction even if many neighbours are present.
    usable = np.linalg.eigvalsh(gram)[:, 0] > 1e-9
    gradient = np.full((nx * ny, dimensions, 3), np.nan)
    gradient[usable] = np.linalg.solve(gram[usable], rhs[usable]) / spacing_m
    return gradient.swapaxes(1, 2).reshape(nx, ny, 3, dimensions)


def nye_tensor(gradient):
    """Return alpha = gradient.T - trace(gradient) I in inverse metres."""
    trace = np.trace(gradient, axis1=-2, axis2=-1)
    return np.swapaxes(gradient, -1, -2) - trace[..., None, None] * np.eye(3)


def density_maps(full, planar, burgers_m=0.295e-9):
    """Compute four entrywise density estimates (m^-2) and their common mask.

    G[i,j] is rotation component i differentiated along Xj. On a plane
    the fully known Nye entries are alpha12, alpha13, alpha21, alpha23,
    and alpha33. The remaining diagonal terms share the unknown G33.
    """
    if not np.isfinite(burgers_m) or burgers_m <= 0:
        raise ValueError("Burgers magnitude must be a finite positive length in metres")
    alpha = nye_tensor(full)
    a, b = planar[..., 0, 0], planar[..., 1, 1]
    # The diagonal alpha33 = -(G11 + G22) survives removal of all d/dX3 terms.
    known = (abs(planar[..., 1, 0]) + abs(planar[..., 2, 0]) +
             abs(planar[..., 0, 1]) + abs(planar[..., 2, 1]) + abs(a + b))
    return {
        "nye_3d": alpha,
        "density_3d": np.sum(abs(alpha), axis=(-2, -1)) / burgers_m,
        "density_zero_fill": (known + abs(a) + abs(b)) / burgers_m,
        "density_five": known / burgers_m,
        "density_lower_bound": (known + abs(a - b)) / burgers_m,
        "common": np.isfinite(full).all(axis=(-2, -1)) & np.isfinite(planar).all(axis=(-2, -1)),
    }


def analyze_section(rotations, section=16, *, spacing_m=1e-6, cutoff_rad=0.009, burgers_m=0.295e-9):
    """Reconstruct a single X3 section of a regular cubic orientation grid.

    The input axes are (X1, X2, X3, matrix row, matrix column), and missing
    orientations are NaN. Output maps use (X1, X2). Curvature maps append
    (rotation component, derivative direction), in rad/m. The planar fit uses
    only neighbours in the section. A NaN marks a rank-deficient local fit.
    """
    rotations = np.asarray(rotations, dtype=float)
    if rotations.ndim != 5 or rotations.shape[-2:] != (3, 3):
        raise ValueError("Expected (X1, X2, X3, 3, 3) rotation matrices")
    if not isinstance(section, (int, np.integer)) or not 0 <= section < rotations.shape[2]:
        raise ValueError(f"Section index must be between 0 and {rotations.shape[2] - 1}")
    if not np.isfinite(spacing_m) or spacing_m <= 0 or not 0 < cutoff_rad <= np.pi:
        raise ValueError("Use positive finite grid spacing and a cutoff in (0, pi] radians")
    full = _fit_section(rotations, section, 3, spacing_m, cutoff_rad)
    planar = _fit_section(rotations, section, 2, spacing_m, cutoff_rad)
    return {"curvature_3d": full, "curvature_2d": planar, **density_maps(full, planar, burgers_m)}


def analyze_volume(rotations, **kwargs):
    """Analyze every X3 section. The first three output axes are X1, X2, X3."""
    sections = [analyze_section(rotations, k, **kwargs) for k in range(rotations.shape[2])]
    return {key: np.stack([s[key] for s in sections], axis=2) for key in sections[0]}
