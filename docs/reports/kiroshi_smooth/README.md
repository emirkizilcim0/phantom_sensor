# Kiroshi Optics | Live frame pacing and inference checks

[Live simulator capture](live.png) · [Astra replay](astra.png) · [Eye animation](../../assets/kiroshi_eye.gif) · [Loading animation](../../assets/kiroshi_loading.gif) · [Raw frame times](timing.csv)

## Windows test

A 1340 × 840 window ran the simulator on Area_1 with Astra and live Sionna radio synthesis. The preview injected turn input for three seconds and forward input for three more, then released the keys to start listening. Startup time is excluded.

| Phase | Display FPS | Median frame | P95 | P99 |
|---|---:|---:|---:|---:|
| Drive inputs | 59.4 | 16.62 ms | 17.85 ms | 22.23 ms |
| After release | 60.1 | 16.61 ms | 17.49 ms | 17.91 ms |
| Entire preview | 59.8 | 16.61 ms | 17.56 ms | 18.66 ms |

The [earlier mixed preview](initial_timing.csv) averaged 59.5 FPS. The table above uses the restored circular iris.

The real radio worker delivered 650 simulated packets during this short run. The first 400 arrived 13.48 s after the preview started, about 7.48 s after key release. On the previous stationary-only preview, the 99th percentile was about 245 ms. The runs used different motion and system load. Performance will vary, especially on long sessions and during scene changes. The short run does not establish a guaranteed 60 FPS.

## Accuracy and timing

One worker performs each full sensor step in order. No inference model, weights, radio settings or input resolution changed. During inference, the main thread uses the last completed sensor snapshot and draws the camera and Wi-Fi animation. Input actions wait for the scan boundary. Camera smoothing only affects display coordinates. There is no prediction extrapolation. Display FPS differs from the sensor rate and the rate of simulated time. Recording and scripted self-tests retain the synchronous path.

An identical recorded radio replay compared synchronous and threaded results over 54 steps, including a turn and radio reset. All 279 captured arrays matched exactly, including the robot pose, belief maps, search regions and heatmaps where available. Detection states, scores, distances, packet counts and reported funnel coordinates were compared too. This is a regression check for the recorded input. It does not measure localization quality in new rooms.

## Reproduction

From the repository root:

- `python -B simulation/v6next/ui_parity.py` checks predictions with a recorded stream.
- `python -B simulation/v6next/ui_benchmark.py` checks rendering, control selection, camera alignment and distance fields.
- `python -B scripts/brand/preview_simulator.py --drive-test` opens a temporary live simulator and replaces this folder's timing CSV and live capture.
- `python -B scripts/brand/render_assets.py` and `python -B scripts/brand/render_screenshots.py` regenerate branding and display fixtures.

The map starts in dim mode. Press B to switch palettes, F9 to view timings and V to hide truth overlays for presentation.
