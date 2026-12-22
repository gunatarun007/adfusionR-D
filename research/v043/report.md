# Surface Lock · V0.4.3 research preview

**The 70% target was met on the laptop and both moving controls.** The TV showed 44% less edge-relative jitter. Its replacement geometry is now fixed for the entire clip. The monitor and changing-picture control already had stationary transforms. This is a selected stability test, not a new estimate of placement success.

## Same-source comparisons

| Scene | Edge-relative RMS jitter, px/step | Reduction | Drift, px | Rectified MAE | Estimated lag, frames |
|---|---:|---:|---:|---:|---:|
| Laptop 6586294 | 0.379 → 0.093 | 75.4% | 1.056 → 0.228 | 0.543 → 0.265 | +0.014 → −0.066 |
| Monitor 5659639 | 0.030 → 0.030 | 0% | 0.185 → 0.185 | 0.0182 → 0.0189 | Stationary |
| TV 5571655 | 0.072 → 0.041 | 43.7% | 0.866 → 0.040 | 0.0607 → 0.0287 | Stationary |
| Changing playback control | 0 → 0 | Already fixed | 0 → 0 | 0.00003 → 0.00175 | Stationary |
| Pan control | 0.993 → 0.115 | 88.5% | 0.501 → 0.113 | 1.690 → 0.622 | −0.010 → −0.002 |
| Zoom and tilt control | 0.559 → 0.142 | 74.5% | 0.508 → 0.089 | 0.928 → 0.612 | −0.004 → −0.0001 |

All 525 paired frames came from byte-identical source clips and adapted ALTO PNGs across versions. The first three scenes are real, four-second green-backed shots. The three controlled three-second tests use one real monitor frame with generated playback, sinusoidal translation, or zoom with rotation and a time-varying projective term. They are not independent real camera recordings. Real-world dark or changing programmes, obscured frames and long takes need more validation. This set informed algorithm development. The design is offline and uses up to three frames of look-ahead. No whole-frame delay was apparent from the moving controls. Fractional estimates on slow natural footage are noisy.

## Diagnosis and changes

Replaying the V0.4.2 tracker reproduced the saved quads exactly. The laptop switched from peripheral flow to an independently fitted outline on 13 frames when a single coordinate exceeded the 1.6 px threshold. During diagnosis, half-chroma edge sampling around each baseline quad measured 0.149 px RMS before that switch, 0.285 with the independent fits alone and 0.393 after switching. Only five frames attempted the optional projective model. These measurements implicate abrupt border replacement more strongly than projective fitting alone. The final table uses a fixed sampling region for both versions to avoid following tracker noise.

The TV crossed the old 0.55 px identity threshold once, between frames 19 and 20. The monitor stayed fixed, but its bottom edge was about 2.3 px inside the active picture. The old exposure filter also softened alpha into the original programme. Resampling and decoding can produce small changes even with a constant warp.

The new screen path tracks peripheral landmarks with forward/backward LK and robust similarity or projective fits. It measures grayscale gradients on four narrow normal strips and fits lines with robust outlier removal. The image content inside the panel is excluded from landmark selection. A high-confidence root-verified keyframe can recover a weak direct estimate. Recovered frames cannot become keyframes, limiting chained drift. A failed second check rejects the clip. The paired runs required no recovery. A forced reference-loss test exercised recovery.

A stationary lock requires agreement from the physical edges and peripheral tracks plus a check for slow center movement. Other trajectories use a short symmetric filter with bounded corrections, confidence weighting and reduced gain at rapid motion or reversals. Each transform maps from the refined first frame. Creative selection, the original rectified asset, lighting and foreground handling remain in place. The 2× coverage mask limits ink separately from texture filtering. Mixed pixels next to uniform trim use exterior color samples to remove programme spill without dilating the advertisement.

## Evaluation details and limitations

- [Raw metrics](metrics.csv) use RMS first differences of the four corner residuals relative to the physical reference. For the three original clips an evaluation-only color measurement fits half-height green chroma crossings on 150 profiles per side in a fixed strip about the baseline median. This is an approximate witness, not surveyed ground truth. The tracker itself uses no green key. For controls the reference is the known transform of the source aperture.
- Drift is mean corner displacement of the residual between the first and last five-frame averages. Signed lag is a least-squares projection of centered residual onto negative centered reference velocity. A negative value indicates a lead. Delay is undefined for static scenes. The TV raw corner step fell from 0.0595 to 0 px. Source edge estimates still vary, so the TV did not reach 70% on the specified relative metric.
- Interior MAE compares consecutive decoded frames rectified by the reference to 320 × 180, excluding a ten-pixel rim. Units are 8-bit channel values. The slight increases for the fixed monitor and playback control are reported. These tiny changes can include compression and interpolation.
- Mean green-dominant pixels per frame in the reference outline band fell from 86.9 to 0 on the laptop, 1,361.7 to 47.6 on the monitor and 1,331.9 to 25.4 on the TV. The diagnostic requires green to exceed both other channels by more than 30. Residual fringe remains, especially at corners. The estimate does not certify a perfect matte or exact bezel coverage.
- All 69 automated tests passed. Five prior successful wall renders matched archived SHA-256 hashes after a serial retry. The first concurrent wall run exhausted memory. The billboard 3007426 render matched V0.4.2 byte for byte. Chrome verified stationary and moving status, ratio handling, preview, downloads and reset. No product development or paid APIs were used.

## Reproduction

Use the [Playground setup](../../playground/README.md). Keep the three numbered V0.4.2 worker folders under OLD. Generate controls in an empty directory with the command below. Process those controls in screen mode on V0.4.2 and process all six inputs on V0.4.3. Keep the control truth arrays alongside the old control results. Each folder needs motion_original.mp4, motion_adfusion_output.mp4 and motion.npz.

    python screen_controls.py OLD/5659639 CONTROLS
    python measure_lock.py OLD CONTROLS NEW REPORT
    python -m unittest discover -v

Normal and Magnified run at 25 FPS for 21 seconds. Slow uses a fixed corner crop at quarter speed for 84 seconds. The same source region is used on both sides. See release Credits.md for permissions and attribution.
