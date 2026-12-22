# Unified replacement research · V0.4.1

**Decision — keep experimental.** Three of 17 eligible new clips passed a visual spot check (17.6%). The target was 80%. Seven rendered, so even accepting all outputs would yield only 41.2%. All three predeclared negatives were rejected. Do not use an automatic completion event as an acceptance metric.

| Evaluation | Eligible | Rendered | Visual passes |
|---|---:|---:|---:|
| Published V0.4 replay | 11 | 5 | 4 |
| Same clips with V0.4.1 | 11 | 5 | 4 |
| New signs, boards and posters | 8 | 3 | 1 |
| New ordinary screens | 9 | 4 | 2 |

## Method

The published branch at b66c082 was replayed through the local Playground worker before editing. All 11 original clips informed development. Commit a6e5745 froze [20 new excerpts](frozen.json) before detector changes. Ten are printed or physical signs and ten are ordinary displays. B01, B07 and D02 were marked unsuitable before tuning. These are short clips from just six NASA archive videos, with repeated settings, exhibit signs and mission control overrepresented. B08 and B10 show the same printed design at different scales. They are correlated samples. The set has limited outdoor commercial billboard coverage. No footage from this set was used for tuning after scoring began.

An approximate visual pass requires the right physical unit, plausible perspective, stable placement, no obvious clipping into the frame and no clearly visible remaining programme at the inspected positions. I compared first, midpoint and end samples of the new outputs plus enlarged first-frame crops. The original comparisons also had source and output spot checks. This is a single-reviewer assessment without independent corner ground truth. Small residual edge errors can remain. Scores do not establish subpixel accuracy or uninterrupted occlusion quality.

## Original failure investigation

The V0.4 line traces refer to the first frame of opportunities.panels. Candidate counts refer to specific filters, not unique physical objects. The diagnostics and replay establish the following stages.

| Clip | V0.4 cause | V0.4.1 observation and possible next experiment |
|---|---|---|
| 3360182 | The night billboard produced 1,260 undersized contours. All 14 remaining outlines failed convex quadrilateral extraction. | A candidate now exists, but motion consensus fails at zero-based frame 23. Adjacent animated content is a possible contaminant. Evaluate masks for neighbouring displays. |
| 5086597 | Both surviving billboard polygons missed the 58% sign-class gate. | No supported reference panel. Test instance masks that distinguish curved boards and poles. |
| 3633572 | Two billboard polygons failed the same semantic gate. A bright curved display spans much of the scene. | Still no supported panel. Evaluate separate planar sections before any warp. |
| P03 | A clock occluded the upper left corner. The accepted poster started at y=63 versus y=22 on the right, leaving an original wedge. | The inconsistent edge geometry is rejected. Recover hidden corners only with independent line and occlusion evidence. |
| 11999587 | All 93 contours in the low-light CRT shot failed the area test. | A display is detected and rendered but the rectangular fit includes casing around the rounded glass. Test a curved aperture matte. Counted as failure. |
| 3290180 | Three CRT polygons failed semantic support despite visible screen edges. | NanoDet supports a proposal, then anchor consensus fails at frame 29. Test persistent landmarks farther from the changing static. |
| 6771538 | The oblique laptop had one convex proposal which failed the geometry gate. Its image is green-tinted. | A proposal now tracks until inconsistent motion at frame 58. Evaluate independent lid tracking with line reinitialization. |

The four visually retained cases are 3007426, 5659639, 6586294 and 5571655. The change recovered no additional visually approved cases in the original eleven. A false acceptance on P03 was replaced by one on the dark CRT.

## New cases

- B01, B07 and D02 rejected as intended. A mostly hidden banner, cylindrical portrait and clipped display are poor planar targets.
- B02, B04, B05, B06 and B09 lacked a sufficiently supported proposal. Small, truncated, oblique or occluded targets are visible. D08 failed the same stage in a dark room. No single failing subfilter was established for these cases.
- B03 replaced a printed detail inside a banner. B08 crossed the left edge of the framed page. B10 covered the page interior convincingly.
- D01 crossed a partition between adjacent feeds. D05 covered part of a foreground label. Treat these ambiguous boundaries as failures. D06 placed on the laboratory monitor and D09 followed a dark, oblique stadium display through changing playback.
- D03 and D07 lost exterior anchors. D04 left the valid image bounds. D10 failed consensus at frame 39. The exact origin of these correspondence failures is unverified.

## Architecture and references

[LearnOpenCV's billboard example](https://github.com/spmallick/learnopencv/blob/master/Homography/virtual-billboard.py) illustrates a four-point composite. [TV and monitor de-skewing](https://github.com/SuperiorKe/TV-Monitor-Detection-and-De-skewing-Script) addresses the single-image detection and rectification problem. [OpenCV squares](https://github.com/opencv/opencv/blob/4.x/samples/python/squares.py) illustrates multichannel polygon search. The system also has to decide which of several nested or adjacent rectangles is physical and maintain it over time.

The first frame uses the existing SegFormer B0 ADE mask and, for screens, [NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) TV/laptop boxes. These lightweight alternatives were tested instead of running Grounding DINO or SAM 2. No speed comparison with the larger models is claimed. Multichannel contours, contrast enhancement and line segment intersections generate proposals. Robust line fitting, side coverage, semantic or box evidence and bezel cues rank them. No green key is used. A first-frame miss remains fatal.

Reference-relative forward/backward LK features outside the target drive robust similarity estimation. A homography must improve residuals with broad support. Near-identity estimates snap to the reference. Four edge checks constrain refinement. The tracker can still follow other screens near the selected panel. Strong motion, occlusion and disappearing borders can cause rejection. Rendering uses the existing projective resampling, shutter, Print layer and hybrid person detector. Connected foreground changes are separated from programme changes heuristically. Print uses fixed reference gain. Display uses fixed emission and black level. Neither profile models radiometry or reflection accurately. Product and horizontal development stayed paused. The explicit wall path is unchanged.

## Measurements and reproduction

On the RTX 4050 Laptop GPU with 6 GB VRAM, ONNX Runtime DirectML with CPU fallback processed one warm-up then 11 reference images. Median and p95 session calls were 3.39 and 4.34 ms for NanoDet at 416 square, 27.08 and 33.76 ms for SegFormer at 512 square. Device-wide snapshots after inference were 67 and 250 MiB respectively. These are not peak allocations. NanoDet TV/laptop scores exceeded 0.30 on all six original screen references. SegFormer had zero combined screen/sign pixels on 3290180. The deployed worker uses OpenCV DNN and the existing CPU segmentation runtime for portability. These GPU timings exclude session startup and postprocessing.

The [CSV](benchmark.csv) and [JSON](benchmark.json) include all worker outcomes. Completed original runs had median 9.86 FPS and 10.14 s elapsed. New renders had median 6.48 FPS and 13.89 s elapsed. Highest sampled process-tree RSS was 678 MB. Other validation jobs ran concurrently. Anchor RMSE measures the motion fit. Corner step includes real motion. Rectified mean absolute error includes foreground changes. None measures true physical corner error. Source timing, sizes, frame counts and audio hashes where present are verified by the worker. Evaluation excerpts from NASA were prepared silently. No paid API calls were used.

Run the [Playground setup](../../playground/README.md) with NanoDet installed, then run python -m unittest discover -v. To reproduce a worker pass, prepare one folder per ID with motion_original.mp4, source.json from playground.media.metadata and mode.txt containing the manifest mode. Run python -m playground.worker followed by the folder path. Archive sources may change. Use the frozen hashes to check local copies. No weights or raw clips are committed.

All 56 tests passed. The frontend build passed. Chrome tested explicit print, explicit screen, automatic mode, diagnostic image decoding, downloads, reset and rejection. The 30-case wall replay matched the previous output hashes or rejection reasons. This is a research preview for manual evaluation.
