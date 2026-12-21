# AdFusion R&D

AdFusion explores placing advertising on physical surfaces in creator video while preserving the original performance. This Windows research build places one opaque poster on a simple wall in a single locked shot or a moderate pan. It runs locally on CPU with no account, GPU weights or network access required for compositing.

![Original above, fictional ALTO poster on the rear wall below](research/demo.jpg)

Adapted from [Wheelchair basketball 3](https://commons.wikimedia.org/wiki/File:Wheelchair_basketball_3.webm) by Splash tv, 2014. Trimmed, transcoded and composited with fictional ALTO artwork. This still and adapted footage are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No endorsement is implied. See the [motion report](research/report.md) and [measured results](research/metrics.json).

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
