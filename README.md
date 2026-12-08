# How much dislocation structure survives in a 2D titanium section?

A planar orientation map can reveal where a crystal lattice bends. A volume scan also measures how its orientation changes on either side of that plane. How much does the missing direction matter for locating high-density regions and estimating their magnitude?

On the titanium section shown below, the five tensor entries observable in 2D retain **50.2% of the 3D density estimate** at the median pixel. Yet they locate **300 of the 391 pixels** that rank in the top tenth of the 3D map. The prominent band remains visible even where the planar estimate loses much of its magnitude.

![Two maps of the same titanium section share a density scale. A third map compares their highest-density pixels, and a chart shows the median 2D-to-3D ratio across 31 sections.](docs/titanium-section.png)

The input is a measured lattice-orientation volume from commercially pure titanium near a slip-band and grain-boundary intersection. Guo et al. acquired it by differential aperture X-ray microdiffraction. The plotted section is the 17th stored X₃ plane (index 16), corresponding to the section in their Figure 4. Every map above was computed from the deposited measurements. Gray pixels have insufficient data for a matched comparison. [Guo et al., *Acta Materialia*](https://doi.org/10.1016/j.actamat.2019.10.031) · [Guo and Britton, orientation data](https://doi.org/10.5281/zenodo.3521826)

## Magnitude and location

All three comparisons use the same 3,902 pixels. At each pixel the planar density is divided by the full 3D estimate. For the location test, each map supplies its own 90th-percentile cutoff. The last column counts how many of the 391 highest-density pixels in 3D also pass the planar cutoff.

| What the planar estimate uses | Median 2D / 3D | Spatial rank correlation | Top 3D pixels recovered |
| --- | ---: | ---: | ---: |
| Five directly observable tensor entries | 50.2% | 0.797 | 300 / 391 |
| Missing derivatives set to zero | 64.3% | 0.799 | 301 / 391 |
| Smallest density consistent with the in-plane derivatives | 63.4% | 0.795 | 276 / 391 |

For the five-entry estimate, the middle 80% of pixelwise ratios spans **30.8% to 71.5%** on this section. Across all 31 parallel sections, the section median ranges from **42.4% to 61.4%**, and top-tenth recovery ranges from **48.3% to 84.6%**. These ranges describe different parts of one specimen.

## From orientations to density

1. **Measure local rotation.** The dataset contains 118,054 indexed orientations on a 23 × 194 × 31 grid with 1 µm spacing. Around each voxel, the code fits signed relative rotations against position. The 3D fit uses up to 27 positions. The planar fit sees only the nine positions in its own section. A 0.009 rad misorientation cutoff keeps large jumps across grains out of the fit. Missing or geometrically insufficient neighborhoods stay masked.
2. **Calculate a density proxy.** Let $G_{ij}$ be the derivative of rotation component $i$ along $X_j$. Neglecting elastic strain gradients, the Nye tensor in this convention is $\alpha=G^\mathsf{T}-\mathrm{tr}(G)I$. The scalar estimate is $\sum_{ij}|\alpha_{ij}|/b$ with Burgers vector magnitude $b=0.295$ nm, following Eq. 8 of Guo et al. It measures geometrically necessary dislocation content associated with lattice curvature. Individual dislocation lines and statistically stored dislocations are outside this measurement. [Paper and equations](https://doi.org/10.1016/j.actamat.2019.10.031)
3. **Account for the missing direction.** A section supplies six rotation derivatives and fixes five individual Nye entries. Setting the three missing derivatives to zero gives one possible tensor. Minimizing the entrywise sum over all possible values of those derivatives gives a sharper lower bound than counting the five entries alone. The extra term is $|G_{11}-G_{22}|/b$. That bound holds for a completion of the *same planar fit*. The separate 3D fit uses a different neighborhood, and its estimate falls below the planar bound at 194 matched pixels on section 16.

As a separate check, the deposit includes the authors' density maps from an inversion using 33 dislocation types. Across 3,895 pixels positive in all four maps, the 3D proxy has a Spearman rank correlation of **0.876** with their 3D result. The zero-filled planar proxy has a correlation of **0.917** with their 2D result. This checks the spatial ordering produced by two calculations on the same diffraction measurements. [Deposited density maps](https://zenodo.org/records/3521826)

## Run the comparison

Run these commands from the repository directory using Python 3.12.

```sh
python -m pip install -r requirements.txt
python sources.py --data data
python study.py --data data --section 16 --output output
python -m unittest -v
```

The download is the authors' 17.9 MB MATLAB file. If you already have it, use `python sources.py --original /path/to/GND_data_Zenodo.mat --data data`. The loader checks the deposit checksum and SHA-256. Once the file is present, the analysis runs offline.

To explore another section, change `--section` to any index from 0 to 30. Try section 29 to see where the five-entry map loses more of the high-density pattern. Four files are written to `output/`.

- `titanium-section.png` with both density maps on the same color scale, the top-tenth overlap, and the section-by-section ratios.
- `sections.csv` with counts, density ratios, rank correlations and overlap thresholds for each section and method.
- `section-fields.npz` with the four numerical density maps in m⁻², their common fit mask, and the selected index. Array axes are X₁ and X₂.
- `summary.json` with the selected section's statistics, the range across sections and the comparison with the deposited density maps.

## Sources and reuse

Yi Guo, David M. Collins, Edmund Tarleton, Felix Hofmann, Angus J. Wilkinson and T. Ben Britton (2020), *Dislocation density distribution at slip band-grain boundary intersections*. Acta Materialia **182**, 172–183. [Article](https://doi.org/10.1016/j.actamat.2019.10.031)

Yi Guo and Ben Britton (2019), *Micro-Laue diffraction data used in the publication “Dislocation density distribution at slip band-grain boundary intersections”*, Zenodo, version 2. The orientations and published density maps are available under Creative Commons Attribution 1.0 Generic. The figure in this repository was newly calculated and plotted from those data. Retain the dataset attribution when reusing it. [Dataset](https://doi.org/10.5281/zenodo.3521826) · [License](https://creativecommons.org/licenses/by/1.0/)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

Guo and Britton's deposited rotation fields and published dislocation-density maps retain their CC BY 1.0 Generic license.
