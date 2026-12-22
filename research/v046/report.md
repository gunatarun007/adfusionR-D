# V0.4.6 · Surface-aware recovery experiment

**Decision — keep experimental.** The new tracker recovered the portrait reference. On the [precommitted test set](frozen.json), both engines produced one plausible placement in ten eligible clips (10%) and one false placement in four controls. The 80% gate failed. No evidence supports wider creator trials.

## Reference investigation

The local starting commit matched the published recovery branch and preview at ed8d62b6bd3365d2e5693a4f2b936c200211dad2. All indices below are zero-based. The silent upright MP4 has 956 frames at 25 Hz, 720 × 1366. Playground prepares a re-encoded 500-frame excerpt. I traced fit exceptions, inspected segmentation and inverse depth, reran the anchor pass without person masking and measured input differences across the full recording before changing the engine. There was no obvious hard cut. The approach to the camera, moving subject and foreground phone introduce occlusion and parallax. Focus later transfers to the phone.

| V0.4.5 stage | Playground input | Raw recording |
|---|---|---|
| First failed projective LK fit | 61, 48/63 inliers spanning 120 px horizontally | 63, 45/51 spanning 147 px |
| SIFT fails to rescue LK | 69, 8/16 spanning 157.67 px | 69, 9/16 spanning 157.65 px |
| Independent patch fallback | 12, 82/161 votes (50.93%) | 11, 85/165 (51.52%) |
| Persistent anchors | Zero survivors after persistence filtering with and without people exclusion | Unmasked check failed at 573 with 18 inliers |

The reported frames 62, 68 and 13 and 53.5% consensus did not repeat exactly. The same failure mechanisms did. Encoding and indexing can affect comparisons. No single discrepancy was causally isolated.

* motion_tracking.fit requires ten inliers and horizontal support across 22% of image width (158.4 px here). Narrow window features do not constrain a projective fit across the entire wall. The safety check was justified. track used a fixed upper 39% and frame-zero descriptors. motion.process already ran segmentation, but register received no wall region. robust.register only retried full-frame similarity for two specific geometric errors. The patch tracker used unmasked templates across different depths. Its 57% consensus guard prevented an unsafe global fit.
* anchors.recover required widespread persistent structure across eleven views with an 85% survival criterion. Changing visibility and focus undermine this assumption. Relaxing that cutoff would admit foreground tracks.
* surfaces.discover combines registered semantic votes, edge barriers and visibility. geometry.apply_geometry uses relative depth with structural evidence. The first localized render crossed a low-contrast return beside the window despite passing semantic checks. A directional morphological black-hat check now removes persistent shallow folds from localized placement support. The final result uses a different patch of wall selected automatically.
* replacement supplies semantic and structural proposals. recovery.discover_sequence used fixed-coordinate overlap across five samples. It can now obtain one additional vote for a displaced candidate using exterior landmark motion, perimeter refinement, independent detection overlap and a reverse projection within three pixels. No change to the final perimeter, shape, stability or occlusion gates. This does not resolve low-contrast bezels, missing semantic proposals or ambiguity between graphic layouts and physical surfaces.

## Tracking and rendering

Adaptive robust mode restricts initial LK and SIFT reference features to a neighborhood of the largest confident wall component, excluding the initial person mask. When the primary track fails or relies on patch consensus, plane_track.follow uses an inverse-depth band and distributed features around that region. It excludes detected people in every target and at keyframe creation. The local similarity maps are composed back to frame zero. The current key, recent keys and original reference allow recovery. The normal refresh interval is 12 frames, with early refresh after a fallback. Forward/backward flow, RANSAC, inlier area and spread, residuals, a refit on three quarters of the consensus and step/scale checks limit unreliable estimates. The refit is an internal consistency check, not independent ground truth.

The neighborhood can include fixtures and off-plane structures. Relative depth supplies a coarse veto, with no metric calibration. More than 10% contamination can bias the depth percentiles. The method still depends on a usable first view. The existing persistent-anchor fallback remains available. Original geometry estimation, perspective rasterization, anti-aliasing, temporal refinement, hybrid person masking, surface lock and dynamic creative code are retained.

The local tracker stops on unsupported motion, a large frame discontinuity or persistent focus loss on projected structural edges. Focus uses the 90th percentile absolute Laplacian against the initial value, with a quarter-strength threshold sustained for about 250 ms. A prefix must cover at least three seconds and half the clip. Otherwise recovery fails and the legacy fallback can run. Unsupported tails pass through without artwork and are re-encoded. Motion arrays cover only supported frames, while visibility and coverage span the clip. This handles a supported opening interval only. There is no automatic reacquisition across subsequent cuts. The poster can disappear abruptly.

## End-to-end checks

| Run | Supported / decoded | Median fit RMS | Peak estimated occlusion | Time | Peak worker RAM |
|---|---:|---:|---:|---:|---:|
| Loopback Playground API | 500 / 500 | 0.562 px | 36.68% | 75.52 s | 618 MB |
| Offline full recording | 684 / 956 | 0.550 px | 23.10% | 90.93 s | 620 MB |

The HTTP test uploaded the long file, generated in wall mode, polled status and downloaded the result and tracking preview. The output matched the worker run byte-for-byte. All four derived videos in each run have the expected frame count and rate. Processing speeds were 6.62 and 10.51 input fps. Other experiments ran concurrently. The raw clip and excerpt choose different sizes and locations because they have different evidence and visibility horizons. Defocus was confirmed at 689 and retroactively stopped the edit at 684 (27.36 s). Frames 684–955 remain unedited. The poster is sharp against a softening wall before this visible cutoff. Hair occludes the print but a light halo is visible along fine strands. Both remain visual limitations.

All frames were decoded for edit and timeline checks. Visual review used sampled full frames, rectified views and crossing crops. These checks cannot certify every edge or exclude brief flicker. The CSV line diagnostic finds the longest initial LSD segment, projects it and searches ±30 px across its normal for the strongest median gradient. Measure change from the initial offset because a parallel window edge can win. Median / p95 absolute change was 2 / 3 px on 500 preview frames and 1 / 2 px on 621 measurable full frames (maximum 12 px). This is a one-axis proxy with possible edge switches, not a 2D drift or poster error measurement. No metric plane or dense occlusion truth was available.

## Local model comparison

Windows, RTX 4050 Laptop 6141 MiB, 16 GB system memory. Candidate trials used isolated ONNX Runtime DirectML 1.22, NumPy 2.2.6, OpenCV headless 4.12 and tokenizers 0.21.4. No runtime dependency added. Paid API spend $0.

* [Official SAM 3.1](https://huggingface.co/facebook/sam3.1) returned HTTP 401. Account access and [custom license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) review are required. No access terms were accepted. The [upstream benchmark](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) does not establish a 6 GB laptop fit. No local performance or quality claim.
* [OWL-ViT](https://huggingface.co/Xenova/owlvit-base-patch32/tree/b75f4e52949639c3bb0b96546ea4149482f6e7ef) quantized CPU took 207 ms median with five prompts. The top box per class prompted [SAM 2.1 Tiny ONNX](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/tree/b9034919d2d898944252ac8984061e0efa48ed21). [Upstream SAM 2](https://github.com/facebookresearch/sam2) uses Apache 2.0 for model checkpoints. No third-party weights are distributed. Four portrait samples and a laptop probe gave 1.879 s cold, about 212 ms warm on NVIDIA DirectML with CPU fallback, versus 1.59 s median CPU. Device-wide peak sampled every 150 ms reached 2032 MiB from 0. The laptop used one box, portrait frames two. These are still-image measurements.
* Rough manual actor polygons at 180 × 342 for frames 0, 68, 249 and 499 gave mean person IoU 0.191 for the detector plus SAM, 0.682 for dilated PPHumanSeg and 0.702 for SegFormer. Three detector-prompted masks missed the subject. This evaluates that prompting pipeline, not SAM with an oracle box. The fourth column in manual.json measures wall agreement against SegFormer, not ground truth. Keep PPHumanSeg for tracking and SegFormer for samples (3.14 s for seven with startup).
* [ALIKED and LightGlue](https://huggingface.co/bukuroo/ALIKED-LightGlue-ONNX/tree/1c577acef500bd9654d8d4d6b97ff7633eda4254) took roughly one second per CPU pair. Of 467, 278 and 370 matches to frames 68, 249 and 499, only 57, 124 and 171 survived person exclusion at both endpoints. Remaining matches need plane verification. No per-frame adoption. Existing Depth Anything V2 Small on DirectML took 3.54 s and 421 MB peak process memory for the two-view reference estimate.

## Frozen benchmark and regressions

Freeze 1d583d5 preceded tuning. Fourteen separate Internet Archive recordings with twelve distinct author fields, five seconds each, no audio, 25 Hz, longest dimension at most 640. The [manifest](frozen.json) records source, license metadata, time, mode, label and hash. Lower resolution is a limitation. The development reference was excluded. Both versions used ALTO and explicit automatic modes. No eligibility changes.

| Outcome | V0.4.5 | V0.4.6 |
|---|---:|---:|
| Completed renders | 2/14 | 2/14 |
| Plausible eligible placements | 1/10 | 1/10 |
| Walls / displays / signs | 1/6 · 0/3 · 0/1 | 1/6 · 0/3 · 0/1 |
| Correct control rejections | 3/4 | 3/4 |
| False placements | 1/4 | 1/4 |

F01 looked plausible in sampled scenes and all 125 small poster crops. Its fit improved from 0.693 to 0.351 px, yet mean corner deviation from the neighboring-frame midpoint rose from 0.307 to 0.377 px. That proxy includes real acceleration. No blanket stability improvement is established. F02, F04, F05 and F06 lost usable structure by frames 4, 2, 1 and 0 respectively. F03 triggered the focus rule at 26. These are rejection stages, not verified underlying scene diagnoses. F07 lost perimeter or exterior support at 46. F08–10 failed discovery. F11, F12 and F14 were correctly rejected. F13 is a graphic layout mistaken for a physical wall by both versions, despite high registration confidence. More evidence of physical scene structure is needed before accepting such compositions.

78 unittest cases passed. Vite production build and changed-scope Ruff checks passed. Whole-tree Ruff reports six existing findings under research/v044. Historical datasets were not exhaustively replayed. No full-speed independent human sign-off. Keep main unchanged.

## Reproduction

Use the existing [Playground setup](../../playground/README.md) and wall mode. For offline research run `python -m research.v046.long_wall input.mp4 new_output_folder` from the repository root on a preverified upright CFR clip. Use `python -m unittest discover` for tests. Place the exact hash-matched benchmark files at `../outputs/v046/held/Fxx/motion_original.mp4` and run `python research/v046/run.py` into a fresh rerun directory. See [paired measurements](benchmark.csv). Raw reference, clips and rendered comparisons remain local pending redistribution clearance. The release contains measurements only.
