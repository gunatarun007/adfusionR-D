# AdFusion V0.4.4 | Real-world surface validation

**Hold controlled creator trials.** Only 3 of 20 eligible clips passed visual review (15%). All three were workstation screens. The two handheld laptop shots failed before frame 3. No signage clip completed. The safest next step is an offline, consented evaluation with a broader creator sample, independently reviewed at playback size. Do not use these results to promise a campaign success rate.

[Protocol](protocol.md) · [Frozen inputs and credits](frozen.json) · [Clip metrics](metrics.csv) · [Frame measurements](timeline.csv) · [Research videos](https://github.com/gunatarun007/adfusionR-D/releases/tag/v0.4.4-preview)

## Design and limits

Freeze 9547faa preceded a single untuned run of e5b5c9a on the published Surface Lock branch. Same Playground worker, strict modes, ALTO, automatic ratio, no manual coordinates or retries. Only research files changed. The local regression suite passed 69 tests. No paid APIs.

Each of 24 different source records contributed one silent five-second excerpt at 25 fps. Widths were 416 (2), 640 (19) and 854 (3). 16 NASA sources, eight Creative Commons sources. Different recordings can show the same environment, notably two views of a firing room sign. Two laptop recordings are from one creator. Prior V0.4.1 source URLs were excluded. This convenience sample emphasizes difficult scenes, short tracks and control rooms. It does not establish generalization to 720p, long takes, ordinary creator channels, Indian signage beyond one Goa street clip, or the wider distribution of posters. Some signage is intermittent or intrinsically ill suited. Eligibility was never revised after testing.

| Frozen group | Eligible | Right physical object selected | Completed | Visual passes |
|---|---:|---:|---:|---:|
| Screens |14|11|6|3|
| Signage and panels |6|2|0|0|
| Total |20|13|6|3|

Selection counts an initial proposal on a plausible intended object, even with inaccurate boundaries or subsequent tracking failure. No unique priority among multiple valid screens was annotated. All six renders targeted actual displays. Seven eligible clips failed discovery, seven failed subsequent verification or tracking. Of four negative controls, all rejected, one after a false proposal. No negative contributes to the visual success rate.

## Visual inspection and measurements

The local review loop paced all 3,000 source frames at 1×, including all 750 synchronized rendered frames and segmentation previews where available. Visual assessment used complete frame strips, first-frame diagnostics, enlarged edge checks and peak-mask comparisons. This was automated real-time decoding plus assistant visual inspection. Uninterrupted human normal-speed viewing and independent rater agreement remain outstanding. Treat passes as provisional. No passing shot demonstrates a complete foreground crossing. Occlusion recall through a human crossing remains unverified.

| ID | Mean corner error px | Mean IoU | Edge step RMS px | Drift px | Rectified MAE | Peak masked % | Worker fps |
|---|---:|---:|---:|---:|---:|---:|---:|
|R04|0.77|.984|.078|.30|5.68|38.76|16.13|
|R05|0.81|.983|.085|.72|.46|0|14.85|
|R06|0.77|.971|.066|.57|1.29|0|16.65|
|R11|1.20|.936|.051|.96|1.87|0|16.62|
|R12|0.96|.961|.050|.35|.95|0|16.08|
|R13|0.59|.969|.073|.46|1.34|10.02|18.45|

- Manual reading of source-only magnified crops at frames 0, 31, 62, 93 and 124 gave 120 corner points in [manual.json](manual.json), clockwise from top left. Target identity was known. Approximate uncertainty of 1–2 pixels, higher at the R11 step and obscured boundaries. Perspective is assessed in the image plane by polygon intersection over union and Euclidean corner errors. Drift is mean corner displacement of the final residual relative to the first. Subpixel differences are below manual precision.
- For dense jitter, interpolate manual references, sample source luminance gradients across each edge at 25 positions and locate the strongest positive median transition within about five pixels. Subtract that position from the tracked midpoint along the inward normal. RMS successive changes across valid pairs give the edge step proxy. 2,962 of 2,976 edge pairs qualified. Low contrast and search-limit peaks are omitted. The estimate can include content, blur and compression noise and miss tangential motion. It is not calibrated subpixel truth.
- Timeline columns give source thumbnail absolute change, rendered mean absolute BGR change inside a tracked 160 × 90 rectification with five pixels removed per side (0–255), masked fraction, raw mean corner step and four signed edge residuals in pixels. Frame zero changes are placeholders. Mask coverage is a proxy, not a labeled pixel error. Blank fields mean unavailable. Low jitter alone missed visible leakage.
- 100.83 s total worker-process elapsed across all attempts. Completed jobs delivered 750 frames at 14.74 fps including process launch. Worker FPS includes analysis and rendering. The worker did not time compositing alone. Sampled peak process-tree RSS was 334 decimal MB at roughly 220 ms polling. Peaks between samples and dedicated VRAM were not measured reliably.

## Per-clip findings

Stages come from the worker and reference diagnostics. Scene conditions suggest failure mechanisms but do not establish causation without further experiments. Frame numbers are zero-based.

| ID | Decision and evidence |
|---|---|
|R01|Gateway reflection. Correct active rectangle, independent bezel and anchor support lost at frame 2.|
|R02|Handheld Dell zoom. Active region found, independent support failed at frame 0 despite a strong interior color.|
|R03|Podcast desk screen touches lower crop. No reliable screen candidate.|
|R04|Fail. VR display geometry stays attached, but changing playback is restored over ALTO. Peak mask at frame 82 covers 38.76%.|
|R05|Pass. Operator workstation, right-hand monitor follows the camera with clean separation from its neighbor.|
|R06|Pass. Oblique small console display follows the physical frame. A nearby hand does not fully cross it.|
|R07|Selected lower monitor. Lost independent support at frame 93 among adjacent displays.|
|R08|Selected small left display beyond the operator. Support lost at frame 7 as viewpoint changes.|
|R09|Small upper-left suspended display in interview. No reliable screen candidate.|
|R10|Laptop partly hidden by arm. Correct object, incomplete visible aperture. Support failed at frame 0.|
|R11|Fail under ambiguity rule. Small upper monitor has a stepped right boundary. The straight replacement appears to span the notch and there is a thin lower rim. Largest sampled corner error 3.17 px.|
|R12|Pass. Far-right monitor remains isolated from brighter neighboring screens. Soft footage limits fine edge assessment.|
|R13|Fail. Small interview screen shows original interface stripes through the right margin at frame 83. Peak mask 10.02%. Nearby recovery events do not establish the cause.|
|R14|Dark reflective bank during a slide. No reliable screen candidate.|
|R15|Night LED advertising, perspective and traffic. No reliable panel candidate.|
|R16|Street camera swings toward distant advertising. No reliable panel candidate at discovery.|
|R17|Narrow vertical sign selected above crowd. Lost peripheral anchors. Worker supplied no frame index.|
|R18|Goa shops visible intermittently through traffic and livestock. No reliable panel candidate.|
|R19|Selected rectangular portion of curved-top room sign. Panel edges unverified at frame 3.|
|R20|Glass-fronted exhibit with pedestrian. No reliable panel candidate. This did not test rendered occlusion.|
|R21|Correct rejection. Podcast laptop lid falsely proposed as a screen, denied at frame 0 by independent support.|
|R22|Correct rejection at discovery. Blurred back of display.|
|R23|Correct rejection at discovery. Moving handheld prints.|
|R24|Correct rejection at discovery. Cropped nonrectangular sign.|

Prioritize independent evaluation of content versus foreground masks on R04/R13 and aperture shape on R11. Investigate physical edge support on the two laptop shots and candidate recall across time for signage. Keep this split as a regression set and freeze fresh footage before evaluating any changes.

## Reproduction and distribution

From the repository root, place matching normalized files at ../outputs/v044/Rxx/motion_original.mp4 and copy frozen.json to ../outputs/v044/sources.json. The manifest records source URLs, start offsets and exact input hashes. Source transcodes used FFmpeg, fit within 854 × 480 with even dimensions, square pixels, 25 fps, no audio, x264 veryfast CRF 19 then 125 frames at CRF 16. Archive derivatives may change. The runner refuses hash mismatches. Use a fresh output directory structure to avoid overwriting existing results.

    python research/v044/run.py frozen
    python research/v044/review.py
    python research/v044/score.py ../outputs/v044

The scoring script reuses the recorded decisions and annotations. It does not independently adjudicate new outputs. Full local comparisons pair the source with the render or the still reference diagnostic on rejection. Public excerpts are a rights-limited subset. See [credits](Credits.md).
