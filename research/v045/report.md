# AdFusion V0.4.5 | Recovery Engine

**Do not begin creator trials.** The frozen creator test produced **0/7** visual successes, below 70%. Every held-out shot was rejected. That explains the absence of false placements on that set. It gives no evidence of good held-out tracking, masks or rendering. No signage shot completed in either set.

[Decisions and measurements](metrics.csv) · [Frame log](timeline.csv) · [Ablations](ablation.jsonl) · [Mask evaluation](masks.json) · [Protocol](protocol.md) · [Held-out sources](held.json) · [Credits](Credits.md)

| Group | Candidate on target | Correct initial selection | Renders | Visual passes | Wrong-object renders | Negative rejections |
|---|---:|---:|---:|---:|---:|---:|
| Frozen V0.4.4 |13/20|13/20|6/20|3/20|0|4/4|
| V0.4.5 regression |15/20|9/20|6/20|6/20|0|4/4|
| Creator subset H01–07 |1/7|0/7|0/7|0/7|0|—|
| All new footage, including creator subset |2/10|1/10|0/10|0/10|0|2/2|

Candidate recall is clip-level visual review of recorded proposals, including partial outlines on the correct object. There is no dense ground truth for every candidate. The old detector saved up to 18 proposals at frame zero. Recovery saves up to eight distinct proposals at each of five frames. Selection requires the actual selected reference to be on a plausible target, even if verification then fails. The new filter lost four net selections. A rendered file alone earns no pass.

## What changed

The existing Playground screen and replacement modes now run batched semantic discovery at five evenly spaced frames. Candidate ranking combines proposal quality, repeated spatial overlap and close-range perimeter support. It requires at least two observations. Overlap is in image coordinates, so fast pans and cuts can defeat it. Auto retains its initial routing and wall fallback. Wall rendering, adapted artwork preparation, lighting and the Surface Lock symmetric filter remain in place. No product or horizontal development.

The chosen frame anchors both tracking directions. Flow features are seeded outside the aperture. The tracker checks the rim in luminance and color and can relocalize a large panel at coarser resolutions before full-resolution verification. A root-verified key and tightly gated adjacent reference support recovery. Interior playback features are not selected as anchors. Optical-flow windows or nearby displays can still contaminate motion, and image transitions can be mistaken for trim. No claim of guaranteed separation.

For displays, raw frame differences no longer restore playback as foreground. The independent PPHumanSeg probability component must continue outside the aperture. Nearby exterior foreground colors constrain uncertain edges. This sacrifices generic nonhuman occluders and people wholly inside the aperture. Printed panels retain their change and human masks. Screen detection still expects a bright inner transition, a limitation exposed by H01.

## Freeze, review and guard

V0.4.4 at 55549c8 is unchanged. The R clips informed development. The engine and independent H manifest were committed at b470913 before any H placement run. No H result informed tuning. The H split uses distinct Internet Archive records with Creative Commons metadata. Three street recordings share Times Square, and the set is small, short, low-resolution and unusually difficult. H03 includes a transition. H09 is clipped. H10 includes cuts. All remain in the denominators. No public H source footage.

At the freeze, seven R renders completed and six passed. A subsequent safety-only change followed review of R13. Its sampled corners looked accurate, but between samples the right edge moved with a jacket. The relative side-length deviation reached 13.96%. A final veto rejects any side whose relative scale differs from the median side scale by more than 8% after normalization by each side's temporal median. This can reject genuine strong perspective changes. The veto was replayed against all seven saved tracks. Only R13 failed, confirmed by a full worker rerun at frame 75. No H case reached this new check. The frozen H results stand without a second H run. The frame log marks R13's discarded preview separately. Its final render metrics are unavailable.

Every source and completed candidate was decoded at 25 fps in sequence, with complete timeline strips, enlarged comparisons, masks and proposal reviews. This is assistant visual assessment backed by real-time automated decoding, not uninterrupted human playback sign-off. All 36 local five-second comparisons decoded, including diagnostic stills beside sources on rejection. The combined reel decoded to 4,500 frames. Human review remains advisable. No paid APIs. All 74 unit tests passed.

## Failure-specific experiments

The recorded pre-change ablations use the original proposal, direct exterior motion and separate rim channels on source samples. The signage control replaces semantic labels with all-sign labels for offline diagnostics only. Counts include duplicates and incorrect objects. The control measures how many geometric proposals survive without semantic exclusion, not ground-truth recall.

| Case | Observation and final decision |
|---|---|
| R01 | Frame 2 still had exterior motion. Luma fitting failed while blue and green support were .76 and .79. Channels alone failed on later samples. Multiscale fitting and 20 recovery frames completed the handheld shot from reference 62. Pass. |
| R02 | At frame 0 luma failed and blue scored .93. New tracking reached frame 47 before failing verification. The later zoom clips the screen. Reject. |
| R04 | At frame 82, 49.25% changed and raw person coverage was zero. Old combined mask covered 38.75%. Removing the display change branch cut the full-shot peak to .0052%. Pass. |
| R11 | Original right-side support was .79–.80 despite a usable median fit. A closer perimeter test excluded the stepped edge. Another physical monitor at frame 124 was selected. Pass on a different target. |
| R13 | At frame 83 raw person coverage was 4.03%, change 13%, combined 10.02%. The interface leak decreased but the fitted edge followed the person. The guard rejects this preview. |
| R15 | Zero initial proposals, two each at 31 and 62. Geometry-only peaked at 22. Later small regions did not establish the intended billboard across time. |
| R16 | Zero at frame 0, eleven at 62 and five at 93. The moving sign candidates each received one vote. Reject. |
| R17 | Initial narrow sign, intermittent later detections and prior peripheral-anchor loss. Up to 64 geometry-only proposals. No repeated verified panel. |
| R18 | Zero semantic candidates at every sample and at most three geometry-only. Small intermittent shop signs. Reject. |
| R19 | Four sampled frames proposed fragments of the curved-top sign. No complete near-edge fit. Semantic removal generated up to 599 proposals. Reject. |
| R20 | No semantic candidate, at most three geometry-only. The glass-fronted exhibit never reached crossing evaluation. Reject. |

Other regression cases retain all original labels. R03 proposed the cropped desk display only once. R05, R06 and R12 passed on the previously successful screens. R07 selected an upper screen but lost verification at 75. R08 had several proposals without sufficient perimeter consensus. R09 and R14 had none. R10 had one partial laptop proposal. R21 and R23 produced spurious lid or print proposals which failed verification. R22 and R24 had no proposals. All four negative controls rejected.

## Held-out failure taxonomy

| IDs | Evidence |
|---|---|
| H01 | Five-frame consensus on the dark home monitor. Minimum positive rim support was zero. Missed eligible target. |
| H02, H03 | Small office monitor and studio display after a transition. No recorded candidate. |
| H04 | Walking vlog with intermittent corridor poster. No candidate. |
| H05 | One fragment on a crowded billboard scene. No complete intended target. |
| H06, H07 | Night and overexposed handheld street footage. No sign proposals. |
| H08, H09 | Wide studio screen and cropped projection. No proposals. |
| H10 | Actual display selected at 62. Verification failed at 63 across a shot change. |
| H11, H12 | Device back produced one unverified proposal. Composited slide produced none. Both correctly rejected. |

## Measurement limits and cost

| Pass | Edge step RMS px | Drift px | Mean quad IoU | Rectified MAE | Worker fps |
|---|---:|---:|---:|---:|---:|
| R01 |.266|.874|.996|.392|6.17|
| R04 |.122|.444|.983|.482|15.74|
| R05 |.085|.720|.983|.481|13.03|
| R06 |.067|.552|.971|1.233|11.40|
| R11 |.045|.484|.946|1.084|11.04|
| R12 |.050|.390|.961|.935|11.07|

The [baseline method](../v044/report.md) uses independent gradient transitions along edge normals and manual corner residuals at frames 0, 31, 62, 93, 124. R01 and the new R11 target use [new source readings](annotations.json). R01 only had 378/496 valid edge steps. The sparse interpolation misses larger handheld excursions. Manual uncertainty is roughly 1–2 px. R04 rectified MAE fell from 5.68 to .48 while its edge-step estimate increased from .078 to .122 px. No universal jitter improvement. Zero renders on H means undefined jitter, drift, leakage and rendering fps there.

Independent fixed-aperture mask tests use 24 pre-existing K03 crossing annotations and five manually traced R13 jacket boundaries at frames 78, 81, 83, 87 and 91. The hidden right edge is estimated from nearby clear frames. These are narrow, uncertain pixel strips. Raw versus protected IoU was 95.52% → 94.81% on K03 and 93.71% → 94.16% on R13. Mean exposed ad alpha on true foreground fell from 3.36% to 1.23% and 18.89% to 5.20% respectively. K03 background false holes increased from 2.44% to 2.84%. These isolate masks, not final encoded visibility. K03 tests the screen mask against a real crossing in a wall scene. It does not modify the wall renderer.

Successful R jobs processed 750 frames at 9.97 fps including startup versus 14.74 fps previously. Total final R elapsed was 173.28 s, H 48.67 s. Peak sampled process-tree RSS was 435 MB and 291 MB respectively. R08, R14, R19 and R20 initially failed during local inference under memory pressure. Their failed attempts added 20.78 s. Retries used one OpenBLAS thread and limited FFmpeg decode threads. Estimates exclude development passes, annotation, discarded R13 render and export. RSS sampling may miss peaks. Disk and memory pressure, concurrent review and downloads affect timing.

## Reproduction

Use the repository runtime and model setup, matching inputs at ../outputs/v044/Rxx/motion_original.mp4 and ../outputs/v045/Hxx/motion_original.mp4. The frozen manifests include SHA-256, URLs, offsets and terms. H samples fit within 640 × 360 at 25 fps, muted, x264 veryfast CRF 22 then CRF 16 for the five-second cut. Source derivatives may change. Run in a clean results tree. The benchmark verifies input hashes before execution.

    python research/v045/run.py frozen
    python research/v045/run.py held
    python research/v045/review.py R
    python research/v045/review.py H
    python research/v045/score.py ../outputs/v045
    python research/v045/masks.py
    python -m unittest discover

Scoring reads saved decisions. Reassess them for new outputs. Mask evaluation needs K03 source, trajectory and manual files. Run ablate.py with the V0.4.4 engine and archived outputs to reproduce the pre-change diagnostics. The original vetoed preview is a separate local audit artifact.

Further research should first address dark-screen contrast polarity, candidate association under camera motion, and explicit evidence of physical trim around occlusion. Freeze new independent creator material before judging those changes.
