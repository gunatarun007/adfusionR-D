# AdFusion R&D

AdFusion explores placing advertising on physical surfaces in creator video while preserving the original performance. This Windows research build places one opaque poster on a simple wall in a single locked shot or a moderate pan. It runs locally on CPU with no account, GPU weights or network access required for compositing.

![Original above, fictional ALTO poster on the rear wall below](research/demo.jpg)

Adapted from [Wheelchair basketball 3](https://commons.wikimedia.org/wiki/File:Wheelchair_basketball_3.webm) by Splash tv, 2014. Trimmed, transcoded and composited with fictional ALTO artwork. This still and adapted footage are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No endorsement is implied. See the [motion report](research/report.md) and [measured results](research/metrics.json).

## V0.3.3 | Local research playground

Run `.\start.cmd` on the configured Windows laptop. See the [playground guide](playground/README.md) for formats, native portrait support, diagnostics, storage and fresh setup. The four downloaded regression videos matched V0.3.2 byte for byte. A separate custom JPEG test rendered a 304 × 540 portrait crop. The branch remains local for manual review.

## V0.3.2 | Optional foreground refinement

Use the unchanged [March 2023 PPHumanSeg ONNX](https://huggingface.co/opencv/human_segmentation_pphumanseg) with its Apache 2.0 license. The renderer verifies the model SHA-256. Omit --person-model to keep V0.3.1 behavior. This mode uses OpenCV DNN locally. It suppresses shadow-shaped gaps during large human crossings. Very small overlaps retain the original matte. On 24 traced kitchen frames foreground IoU improved from 80.71% to 93.63%. Binary foreground misses rose from 0.035% to 0.187%. See [measurements](research/v032/metrics.json).

After Windows setup, use the saved V0.3.1 results as input. Audit scripts use the benchmark layout. The annotation files are evaluation only.

~~~powershell
$old = "../outputs/v031"
$new = "../replay032"
$model = "../outputs/v032/model/human_segmentation_pphumanseg_2023mar.onnx"
foreach ($id in "K03","S01","P03","P04") {
    & $py -m adfusion.motion "$old/$id/motion_original.mp4" alto.png "$new/$id" --model robust --person-model $model
}
& $py temporal_check.py $old $new K03 S01 P03 P04
& $py occlusion_check.py "$old/K03" $new $model
& $py mask_metrics.py $new $model
& $py crossing.py $new "$old/K03"
& $py -m unittest
~~~


## V0.3.1 temporal renderer

The experimental robust mode now filters artwork before perspective minification, applies subpixel shutter integration and motion-compensates uncertain foreground edges. The camera transforms remain unchanged. Local, confidence-weighted wall corrections apply only to the print. Standard projective and similarity modes retain the previous renderer. On the four prior successes, average decoded temporal error decreased on all four. Basketball error fell from 1.753 to 0.653 with a larger file and about 7% lower FPS. See [paired metrics](research/v031/before_after.json) and [component ablations](research/v031/ablation.json).

After Windows setup, point $old at the existing V0.3 clip directories containing the frozen renders, original excerpts, metrics and motion.npz files. Recreate any missing V0.3 outputs in a separate checkout of 513e995 before running this comparison. For new placement benchmarks keep historical reviews separate.

~~~powershell
$old = "../outputs/v03/v03"
$new = "../replay031"
& $py ablation.py $old
foreach ($id in "S01","P03","P04","K03") {
    & $py -m adfusion.motion "$old/$id/motion_original.mp4" alto.png "$new/$id" --model robust
}
& $py temporal_check.py $old $new S01 P03 P04 K03
& $py audit_points.py $new .
& $py temporal_reel.py "$new/S01"
& $py -m unittest
~~~

The paired audit and reel scripts use the fixed benchmark dimensions and S01 cadence. The V0.3 section below describes the earlier frozen experiment.


## V0.3 stress test · experimental

The default paths still reproduce the V0.1 and V0.2 demos. To try the opt-in CPU pipeline after setup, run `python -m adfusion.motion input/game.mp4 alto.png output/experimental --model robust`. It can reject a shot. Treat any render as a candidate for review.

On 30 clips the new mode placed correctly on 4 of 7 eligible shots and declined all 23 unsuitable ones. The held-out comparison tied at 1 of 3 eligible and 9 of 9 correct declines. Keep the default unchanged. See the [report](research/v03/stress_test_report.md), [results](research/v03/benchmark_results.csv) and [sources](research/v03/credits.md).

The robust path checks the reference homography for distortion, retries constrained registration, screens the background for chromatic boundaries and sky, and adapts illumination before foreground comparison. Weakly textured walls and narrow panels remain difficult. Scripts below operate offline once the clips are available.

### Replay on Windows

Run from a Git checkout after the quick start. Use a new results directory because the runner skips finished clips. Supply the 30 distributed excerpts under originals or run the optional download step. Download availability and bit-exact encoding depend on the host, source revisions, CPU and FFmpeg build. A mismatch stops the run. The archived baseline needs this repository's Git history.

~~~powershell
$root = "../replay03"
New-Item -ItemType Directory $root
Copy-Item research/v03/benchmark_manifest.json,research/v03/reviews.json,research/v03/selections.json $root
git archive -o ../baseline.zip 1b575e9747a488bd1cf52d750f53e82756f134c7 adfusion alto.png
Expand-Archive ../baseline.zip ../baseline
& $py excerpts.py $root
& $py benchmark.py $root v02 all --source ../baseline
& $py diagnostics.py $root v02
& $py benchmark.py $root v03 development
& $py benchmark.py $root v03 heldout
& $py diagnostics.py $root v03
& $py audit_points.py $root
& $py summarize.py $root
& $py reels.py $root
& $py endurance.py $root
& $py controls.py ../outputs/original.mp4 ../transform.mp4
& $py -m unittest
~~~

Controls use the earlier clean V0.1 primary demo. Review annotations and sparse mask samples apply only to these renders. Recheck them if pixels change. Future tuning needs new held-out sources. All results below this section describe the original demos.


## Windows quick start

Use PowerShell from the checkout root. Python 3.11+ is required. Tested with Python 3.15.2, OpenCV headless 4.14.0.94, NumPy 2.5.5, imageio-ffmpeg 0.8.2 and psutil 7.2.2. FFmpeg comes from imageio-ffmpeg.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e .
& $py -m unittest
~~~

## Reproduce the moving-camera demo

The following commands download the 2014 original from Commons. SHA-256 of the original WebM is 20f06aa61e8cc6dcd290faf9457a75c1e147e71c5da566d99b3abca39740d0c8. Run in a new output directory or expect previously generated names to be replaced.

~~~powershell
New-Item -ItemType Directory -Force input | Out-Null
curl.exe -fL https://upload.wikimedia.org/wikipedia/commons/d/d9/Wheelchair_basketball_3.webm -o input/game.webm
$ff = & $py -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"
& $ff -ss 0.48 -i input/game.webm -t 10.16 -c:v libx264 -preset veryfast -crf 15 -c:a aac -b:a 192k input/game.mp4
& $py -m adfusion.motion input/game.mp4 alto.png output/motion
& $py -m adfusion.validate_motion output/motion
~~~

Open output/motion/motion_comparison.mp4. The left view is original, the right view contains the poster. Watch the hand at 3.2 s and the referee at 5.16 s. The same directory contains the original excerpt, final MP4, tracking and segmentation previews, before/after PNG, trajectory NPZ and metrics JSON. Keep footage credits with shared media. The seam metric assumes adjacent panel edges like those in this example.

| Benchmark | Observed |
|---|---|
| Moving shot | 254 frames at 1888 × 1062, 25 fps |
| Poster travel | 562 px horizontally and 171 px vertically |
| Median inlier reprojection RMS | 0.655 source px |
| 95th percentile local seam deviation | 0.82 px horizontal, 0.65 px vertical |
| Runtime including comparison | 13.99 s, excluding trim and QA |
| Memory | 326 MB peak Python working set, excludes encoders |
| Cost | Zero external spend |

## Locked shots and regression

~~~powershell
& $py -m adfusion input/original.mp4 alto.png output/locked
& $py regression.py input
~~~

The second command expects original.mp4 and secondary_original.mp4 under input. To rebuild the fixtures download the original WebMs from the linked Commons pages and use the same trim command with these time arguments and destinations.

| Filename | Source and attribution | Start / duration (seconds) |
|---|---|---|
| original.mp4 | [The ultimate hip stretch](https://commons.wikimedia.org/wiki/File:%EB%88%84%EA%B5%AC%EB%82%98_%ED%95%B4%EC%95%BC%ED%95%98%EB%8A%94_%EC%9E%A5%EC%9A%94%EA%B7%BC_%EC%8A%A4%ED%8A%B8%EB%A0%88%EC%B9%AD_I_The_ultimate_hip_stretch,_iliopsoas_stretching.webm), 심으뜸의 마이너스 라이프, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 37.5 / 12.012 |
| secondary_original.mp4 | [Mysore Class – Yoga Workshop](https://commons.wikimedia.org/wiki/File:Mysore_Class_-_Yoga_Workshop.webm), Ty Landrum, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 24.95 / 4.13747 |

These are trims with transcoding, insertion and diagnostic graphics. The regression runner favors intermittent overlap for the second clip via --stress. It checks full decoding, frame counts, rates, audio hashes and pixel differences. All seven regenerated videos matched the archived V0.1 MP4 hashes on the test system. Binary identity may vary across encoders. Media is excluded from Git.

## Pipeline

- preprocess, segmentation, placement and tracking implement sampled motion checks, smooth-wall and face exclusion, ranking and a fixed transform for validated static cameras.
- motion_tracking and wall register the upper background with direct reference LK, RANSAC and optional SIFT recovery, build a registered median and search fully visible rectangular regions. motion projects all four corners each frame and estimates foreground from registered color changes.
- occlusion and refinement handle the locked matte, homographic print warp, lighting, blur, contact shadow and blending. render streams frames into H.264 with copied audio. evaluate and validate_motion perform offline checks.
- Use 16:9 CFR MP4 with even dimensions, AAC audio, zero start timestamps and an opaque portrait print. Motion requires at least 944 px width. Prefer short shots where the upper wall remains visible. A rejection indicates insufficient support or no safe placement. The code does not split scenes or infer metric geometry.

## Boundaries and optional Meta adapter

Smooth-wall heuristics can confuse other flat surfaces. Occlusion assumes a mostly visible background. Complex parallax, wide zooms, handheld translation and repeated obstruction require separate validation. The motion result is one pan with mild perspective change. No generative refinement or live model inference was tested.

Only the locked path accepts --meta. Install the extra with pip install -e ".[meta]" in the environment and supply MODEL_API_KEY through the process environment. See .env.example. No automatic dotenv loading. Default budget is zero. The optional --budget value is a per-run USD estimate ceiling, not provider-side enforcement. Five prompts on 360 frames estimate USD 0.36 at USD 0.20 per thousand frames. Verify account access, current rates and permission to upload before enabling. Incomplete retries may incur new charges. Keep cached streams and masks private. See [Meta's cookbook](https://github.com/meta-models/meta-model-cookbook/tree/main/07_sam/01_api_basics).

## Historical experiments

The original GroundingDINO and SAM2 GPU code and its exact dependencies remain accessible at [9418b19](https://github.com/gunatarun007/adfusionR-D/tree/9418b192fde5eaab600dc4d730d0315bab1a9796). Use git show 9418b19:adfusion/pipeline/detect_objects.py or git show 9418b19:adfusion/pipeline/track_objects.py for the reusable detection and propagation logic. The vendored trees, RunPod setup, synthetic QA and mock depth and reconstruction stages are outside the active build. Historical SAM notes remain in research. No model checkpoint is needed for either local path.
