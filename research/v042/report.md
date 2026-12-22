# Dynamic creative adaptation · V0.4.2

Four successful V0.4.1 replacements were replayed with the same 1200 × 1600 ALTO PNG. Each clip contains 100 frames at 25 FPS. The left panel in each comparison is the actual V0.4.1 fixed composition with its blurred extension. The right panel is the new layout. Both use identical source footage. These deliberately selected clips test creative adaptation only. They do not update the [V0.4.1 held-out detection results](../v041/report.md).

| Surface | Projected edges in px | Estimated W/H | Confidence | Fixed → adapted aspect mismatch | Rectified MAE before → after | Extra setup |
|---|---:|---:|---:|---:|---:|---:|
| Billboard 3007426 | 119 × 126 | 1.308 | 39.2% | 30.24% → 0.02% | 0.193 → 0.161 | 20.73 ms |
| Laptop 6586294 | 351 × 193 | 1.764 | 80.3% | 9.28% → 0.27% | 0.138 → 0.108 | 40.44 ms |
| Monitor 5659639 | 464 × 257 | 1.814 | 91.7% | 2.04% → 0.28% | 0 → 0 | 40.35 ms |
| Television 5571655 | 361 × 223 | 1.699 | 92.8% | 8.62% → 0.19% | 0.035 → 0.027 | 36.06 ms |

## Interpretation

- **Aspect mismatch is relative to the inferred plane.** For the baseline, compare estimated W/H to the old top-edge to left-edge ratio. For each new block, compare its normalized width and height mapped onto that same estimated plane to its original proportions. Report the largest absolute relative difference. Integer raster rounding contributes residual error. This check cannot establish the real aspect of an unmeasured object. The billboard estimate is especially uncertain.
- **Coverage** compares pre-occlusion alpha area to polygon area using the sampled texture and 2× warp. All four were within 0.001 percentage points of 100%. Small overshoots come from rasterization. This measures fill inside the proposed surface. Thin green fringes remain visible at some physical display edges. These are inherited detection and compositing limitations.
- **Cropping** was zero for non-background content by construction. Single-image reflow discards only uniform background rows. The conventional layout retains the whole image. No logo or product is independently stretched. A solid gap is a heuristic and may separate pieces of a lockup. Upload approved variants to retain predesigned layouts. Small legal text can remain unreadable at video resolution. Color values in flat regions are preserved during layout. The existing scene lighting, print response, display black level and encoding still affect final colors.
- **Temporal consistency** uses consecutive mean absolute differences on the engine's 96 × 96 rectified samples excluding the outer seven pixels. Pixel differences are in 8-bit levels and depend on artwork contrast and foreground motion. A lower value alone cannot prove improved stabilization. The maximum corner change against V0.4.1 was exactly 0 px over 400 frames. Mean billboard occlusion changed from 0.2009% to 0.2005% with the new alpha sampling. The three displays remained at zero. These clips do not stress heavy crossings.
- **Overhead** compares setup with three OpenCV threads, one warm-up and ten alternating trials per path, using median times including Print texture construction and the new preview and metadata writes. The same decoded ALTO and tracked quads were used. See [timing](timing.json) and [full worker results](metrics.csv). No paid APIs were called.

## Implementation

The reference quad defines a homography H from the unit square. For a rectangular plane with square camera pixels, centered principal point and zero skew, the norm ratio of the first two columns of K⁻¹H gives width divided by height. Orthogonal vanishing directions constrain focal length. Unstable solutions use the existing focal prior. The confidence heuristic considers sensitivity to one-pixel corner perturbations and focal uncertainty. Low confidence uses a median of perturbed rectifications or mean opposite-edge lengths and disables automatic block reflow. It is not a calibrated probability. Absolute physical dimensions require an external scale reference.

The renderer uses a single selected surface per job. Choose the closest supplied variant by absolute log ratio distance. For a single tall artwork with a dominant solid border and a unique broad blank separator, a wide display may place the two intact groups side by side. Otherwise center the complete artwork with a border-derived background. The billboard used full artwork. The three displays used responsive blocks. The rectified preview and texture are prepared once, then reused with the existing framewise homographies and masks. No detection, tracking or human segmentation weights changed.

## Reproduction

Follow the [Playground guide](../../playground/README.md). Run python -m unittest discover -v. All 62 tests passed, including synthetic projections of portrait, landscape, square, arbitrary and ultrawide rectangles with front-facing and oblique cameras. Browser checks covered automatic fit, invalid ratio rejection, two-format selection, manual override, preview decoding, downloads and reset. Worker verification checked source rate, dimensions, frame count and audio where present.

For paired worker folders generated by benchmark_beyond.py with result.json, motion.npz and metrics.json, run the following with the baseline and experimental parent directories in order.

    python measure_creative.py OLD_ROOT NEW_ROOT REPORT_DIR 3007426 6586294 5659639 5571655

The videos are silent edited research comparisons. See Credits.md in the release. Raw footage and model weights are excluded.
