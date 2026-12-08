"""Measure what survives when a 3D titanium orientation scan is reduced to one plane."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from curvature import analyze_volume
from observations import load_published_densities, load_rotations
from sources import input_path


METHODS = {
    "density_five": "Five observable entries",
    "density_zero_fill": "Zero through-plane derivatives",
    "density_lower_bound": "Minimum over completions",
}


def compare_maps(full, planar, valid):
    """Compare density magnitude and hotspot location on the same section pixels."""
    a, b = full[valid], planar[valid]
    full_cut, planar_cut = np.quantile(a, .9), np.quantile(b, .9)
    high_full, high_planar = a >= full_cut, b >= planar_cut
    overlap = np.count_nonzero(high_full & high_planar)
    ratios = np.quantile(b / a, [.1, .5, .9])
    return {
        "matched_pixels": len(a),
        "median_3d_m-2": float(np.median(a)),
        "median_planar_m-2": float(np.median(b)),
        "pixel_ratio_p10": float(ratios[0]),
        "pixel_ratio_median": float(ratios[1]),
        "pixel_ratio_p90": float(ratios[2]),
        "spearman_rho": float(spearmanr(a, b).statistic),
        "threshold_3d_m-2": float(full_cut),
        "threshold_planar_m-2": float(planar_cut),
        "high_3d_pixels": int(high_full.sum()),
        "high_planar_pixels": int(high_planar.sum()),
        "high_in_both": int(overlap),
        "high_3d_recall": float(overlap / high_full.sum()),
    }


def summarize_sections(fields):
    rows = []
    for section in range(fields["density_3d"].shape[2]):
        reference = fields["density_3d"][:, :, section]
        valid = fields["common"][:, :, section] & (reference > 0)
        for key in METHODS:
            stats = compare_maps(reference, fields[key][:, :, section], valid)
            rows.append({"section": section, "method": key, **stats})
    return rows


def compare_with_publication(fields, published, section):
    """Compare spatial ranks of separate estimators calculated from the same scan."""
    published_2d, published_3d = (volume[:, :, section] for volume in published)
    reference = fields["density_3d"][:, :, section]
    zero_fill = fields["density_zero_fill"][:, :, section]
    values = np.stack((published_2d, published_3d, reference, zero_fill))
    valid = np.all(np.isfinite(values) & (values > 0), axis=0)
    return {
        "matched_positive_pixels": int(valid.sum()),
        "spearman_3d_vs_published_3d": float(spearmanr(reference[valid], published_3d[valid]).statistic),
        "spearman_zero_fill_vs_published_2d": float(spearmanr(zero_fill[valid], published_2d[valid]).statistic),
        "published_median_pixelwise_2d_over_3d": float(np.median(published_2d[valid] / published_3d[valid])),
    }


def draw(fields, rows, section, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(10.4, 8.6), layout="constrained")
    grid = fig.add_gridspec(5, 2, width_ratios=(1, .026), height_ratios=(1, 1, 1, .30, 2.05))
    maps = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    full = fields["density_3d"][:, :, section]
    five = fields["density_five"][:, :, section]
    valid = fields["common"][:, :, section] & (full > 0)
    five_stats = next(row for row in rows if row["section"] == section and row["method"] == "density_five")
    norm = Normalize(0, np.quantile(full[valid], .98) / 1e12)
    cmap = plt.get_cmap("magma").with_extremes(bad="#aeb5bc")
    for ax, values, title in zip(maps[:2], (full, five), ("Density from full 3D curvature", "Density from five entries observable in 2D")):
        shown = np.ma.array(values / 1e12, mask=~valid)
        field = ax.imshow(shown, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_title(title, loc="left", fontsize=11)
    bar = fig.colorbar(field, cax=fig.add_subplot(grid[:2, 1]), extend="max")
    bar.set_label("Density proxy (10¹² m⁻²)")

    both = np.full(full.shape, 0, dtype=int)
    high3 = full >= five_stats["threshold_3d_m-2"]
    high2 = five >= five_stats["threshold_planar_m-2"]
    both[valid] = 1 + high3[valid].astype(int) + 2 * high2[valid].astype(int)
    colors = ["#aeb5bc", "#f8f7f3", "#28799c", "#df922b", "#513452"]
    maps[2].imshow(both, origin="lower", interpolation="nearest", cmap=ListedColormap(colors),
                   norm=BoundaryNorm(np.arange(6) - .5, 5))
    maps[2].set_title("Where are the highest-density pixels in each map?", loc="left", fontsize=11)
    for ax in maps:
        ax.set_ylabel("X₁ index")
    for ax in maps[:2]:
        ax.tick_params(labelbottom=False)
    maps[2].set_xlabel("X₂ grid index (1 µm spacing)")
    guide = fig.add_subplot(grid[3, 0])
    guide.axis("off")
    labels = ("Unavailable", "Below both cutoffs", "3D only", "2D only", "High in both")
    guide.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
                 loc="center", ncols=5, frameon=False, fontsize=9)

    trend = fig.add_subplot(grid[4, 0])
    for (key, name), color, style in zip(METHODS.items(),
                                          ("#246989", "#ad642e", "#633f6e"), ("-", "--", "-.")):
        selected = [r for r in rows if r["method"] == key]
        trend.plot([r["section"] for r in selected], [r["pixel_ratio_median"] for r in selected],
                   style, color=color, lw=2, label=name)
    trend.axvline(section, linestyle=":", color=".42", lw=1.1)
    trend.set(title="How much of the 3D estimate does each plane retain?",
              xlabel="Parallel section (X₃ grid index)", ylabel="Median pixelwise 2D / 3D",
              xlim=(0, fields["density_3d"].shape[2] - 1), ylim=(0, 1))
    trend.legend(loc="lower center", ncols=3, frameon=True, fancybox=False,
                 edgecolor="none", framealpha=1, fontsize=9)
    trend.spines[["right", "top"]].set_visible(False)
    trend.grid(axis="y", color=".88", lw=.6)
    fig.suptitle(f"Titanium lattice curvature · section {section}", fontweight="bold")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--section", type=int, default=16, help="zero-based X3 section for maps (0–30)")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    source = input_path(args.data)
    rotations = load_rotations(source)
    if not 0 <= args.section < rotations.shape[2]:
        parser.error(f"--section must be between 0 and {rotations.shape[2] - 1}")
    fields = analyze_volume(rotations)
    rows = summarize_sections(fields)
    section_rows = [r for r in rows if r["section"] == args.section]
    ranges = {}
    for key in METHODS:
        medians = [r["pixel_ratio_median"] for r in rows if r["method"] == key]
        ranges[key] = [min(medians), max(medians)]
    section = args.section
    lower = fields["density_lower_bound"][:, :, section]
    full = fields["density_3d"][:, :, section]
    valid = fields["common"][:, :, section] & (full > 0)
    report = {
        "section_index": args.section,
        "volume_shape_X1_X2_X3": list(rotations.shape[:3]),
        "indexed_orientations": int(np.isfinite(rotations).all(axis=(-1, -2)).sum()),
        "selected_section": section_rows,
        "range_of_section_median_ratios": ranges,
        "planar_minimum_above_separately_fitted_3d_pixels": int(np.count_nonzero((lower > full) & valid)),
        "published_slip_system_inversion": compare_with_publication(
            fields, load_published_densities(source), args.section),
    }
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "sections.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    maps = {key: fields[key][:, :, args.section] for key in ("density_3d", *METHODS, "common")}
    np.savez_compressed(args.output / "section-fields.npz", section_index=args.section, **maps)
    draw(fields, rows, args.section, args.output / "titanium-section.png")
    for row in section_rows:
        print(f"{METHODS[row['method']]}: median 2D/3D = {row['pixel_ratio_median']:.3f}, "
              f"high-density recall = {row['high_3d_recall']:.1%}")


if __name__ == "__main__":
    main()
