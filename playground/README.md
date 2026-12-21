# Local research playground · V0.3.4

From the Windows repository root run `.\start.cmd` or double-click start.cmd. The installed workspace has already been set up. The launcher uses the local Python environment and serves React and FastAPI together on [127.0.0.1:17334](http://127.0.0.1:17334/). Reopening it connects to the same instance. Keep the launch window running. Use Ctrl+C to stop a foreground instance.

## Run a test

1. Drop an MP4 or select Browse files. FFprobe checks the file and browser preview becomes available.
2. Keep ALTO or select an opaque 8-bit PNG or JPEG. The renderer uses the image aspect ratio. Transparent graphics are unsupported.
3. Generate. Only one job runs at a time. Text indicates the current operation. Frame counts come directly from tracking and rendering. Stages without a known frame count have no percentage.
4. Use the shared play, seek, audio and fullscreen controls. The right-hand selector switches among processed footage, tracking and segmentation. The original supplies playback audio to avoid an echo.
5. Download before Reset. Reset removes the current run folder, including the upload and previews. Locally saved downloads remain. Closing or refreshing the page without Reset can leave files in playground/.runs. The app has no history browser. Session state exists only in memory.

## Format and engine limits

H.264 8-bit 4:2:0 MP4, constant timestamps, zero start, square pixels and one AAC stream or no audio. Three or more frames, even dimensions, both sides at least 160 pixels, long side ≤1366 and short side ≤720. Phone files that rely on rotation metadata must first be exported upright. Variable-rate, anamorphic and HEVC sources are rejected. Uploads over 20 seconds are trimmed locally from the beginning for preview and processing. Only complete frames and AAC packets within 20 seconds are retained. The video excerpt is encoded at the original frame rate and resolution. Exactly 20 seconds passes unchanged. The server verifies the processed frame count, frame rate, dimensions and AAC packet digest against the prepared clip.

The original CLI assumes 16:9 at least 944 pixels wide, uses a 944 × 531 tracking grid and a fixed upper-wall search. Those defaults remain. Playground mode uses that grid for eligible 16:9 uploads and otherwise works on native pixels. The analysis grid, wall search, local refinement and overlays follow the actual aspect. The result and previews use the source dimensions. Smaller inputs may lack the detail or space for a stable placement. This remains a single-shot planar poster renderer. Surface rejection means the engine could not establish a sufficiently stable clear placement.

The placement confidence display is a heuristic, median tracking consensus multiplied by mean unmasked poster area. It cannot determine whether a wall is semantically correct. Tracking RMS is the median inlier fit error in pixels. Visibility and occlusion are estimated from the matte. Processing FPS divides input frames by worker seconds including stream verification. Peak memory is the worker Python process only. The entrypoint runs PPHumanSeg on CPU when overlap warrants it and on sampled frames for anchor recovery. All inference, rendering, fonts and storage are local.

## Setup in a fresh Windows checkout only

Install Node.js with npm, Python 3.11+ and uv. Restore the local OpenCV Zoo March 2023 PPHumanSeg ONNX in models/person.onnx. Retain its Apache 2.0 license. The engine checks the model digest. The original workspace already has these files. For a fresh install the commands below fetch packages and the public model, without sending footage anywhere.

~~~powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe ".[playground,dev]"
npm.cmd --prefix playground ci --ignore-scripts
npm.cmd --prefix playground run build
New-Item -ItemType Directory -Force models
curl.exe -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx -o models/person.onnx
curl.exe -fL https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/LICENSE -o models/LICENSE
.\start.cmd
~~~

The Vite build produces static files. No Node server runs during normal use. FFprobe comes from the pinned Windows npm package. FFmpeg comes from imageio-ffmpeg. For code changes, rebuild the UI with the same npm build command and restart the server for Python changes.

## Smooth walls

When primary registration fails or relies on patch matching, the renderer checks a neutral surface and searches the full frame for persistent background anchors. It compares static, translation, similarity, affine and projective motion on held-out points. A common motion is evidence for a plane, not a depth measurement. Strong parallax, a fully blank shot, large occlusions and distant unsupported placement areas can cause rejection. The tracking preview samples accepted points in green. Segmentation highlights candidate wall pixels and foreground within the edit. The green region is a geometric and appearance estimate. Per-family validation errors are stored in metrics.json under ranking.validation_p85_px for recovered jobs, in tracking grid pixels.

## Browser verification

With the app running, Chrome installed and saved V0.3 source directories under ../outputs/v03/v03, run `python -m playground.fixtures`, then `cd playground` and `node browser-test.mjs S01 P03 K03 P04 P02 portrait vertical small long extended`. The test uses actual media and headless Chrome, writes to ../../work and resets test jobs. The fixture script creates duration and resolution controls, native portrait crops, a smaller silent clip and a JPEG rendition of ALTO. Run `python -m unittest` at the repository root for the engine and FFprobe tests.
