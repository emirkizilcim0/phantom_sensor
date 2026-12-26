# Phantom Sensor | Simulator refresh

Run `python -B slam/robot_rx_pygame.py` from the project root. **Lunar** remains the default. F1–F5 select Pulse, Echo, Orbit, Origin and Lunar. Hover to see the transfer number. B toggles brightness, F9 toggles performance, T toggles ground truth, V enters presentation mode, and M opens the signals page. A numbered circle is a proposed search area. Three circles can represent one hidden person.

[Original scene](before.png) · [Updated scene](astra.png) · [Presentation](presentation.png) · [People](people.png) · [Signals](signals.png) · [Startup](boot.png)

![Lunar validation replay](astra.png)

The first two screenshots show the same W9_22007 validation walk with three recorded listens. Its search sector was unchanged at 150°, 1.25–5.44 m. There was no training, threshold change or promotion. No external artwork was embedded.

## Performance and limitations

The [live capture](live.png) is a separate Area_1 run using a 1340 × 840 Windows SDL window and the Sionna worker. The visible track in that image gives no evidence of hidden localization accuracy. A short stationary run reached 700 packets. The first 400 arrived in 7.09 seconds of wall time. Average display throughput was 32.4 FPS, frame intervals at the median, P95 and P99 were 16.6, 80.9 and 245.3 ms, and median drawing time was 2.87 ms. This timing includes live sensor and inference work between frames. It excludes loading. The first preview measured 28.8 FPS and 5.82 s to 400 packets. Runs vary and do not establish a repeatable end-to-end speedup. The final label spacing tweaks were checked on replay.

The map renderer samples SLAM cells at display resolution and caches the last scene. Camera interpolation affects only the display. The clock limits accumulated work after packet stalls. The simulator still waits for radio data and performs model updates synchronously. Animated UI frames are not new sensor samples. Sensor processing can still stall the display. The launcher runs Windows initialization off the UI thread to keep the iris moving.

The distance field uses the occupied extent plus a margin of 16 standard deviations. Outside the margin the original Gaussian rounds to zero in float32. All eight checks matched the former full computation exactly, including empty and edge cases. One 241-cell-wide footprint in a 1200² grid reduced median field refresh time from 103.5 to 6.3 ms over 12 repetitions per method. Savings depend on explored extent. In a separate recorded replay, cached listening redraws took about 2–4 ms compared with roughly 25–31 ms for forced full overlays. This benchmark does not represent radio throughput.

## Checks

- `python -B simulation/v6next/ui_benchmark.py` compares SLAM fields, checks the older 90° diagnostic, times replay and driving, and exercises model switches, editing mode and the inverse map transform.
- `python -B scripts/brand/render_screenshots.py` regenerates the display fixtures and verifies one sector per track with zero to four tracks.
- `python -B scripts/brand/preview_simulator.py` opens a real window, starts the live worker, saves a capture, prints timings and closes automatically after collecting four seconds of data plus a short viewing interval, or after 60 seconds in the main loop.
- `python -B scripts/brand/render_assets.py` rebuilds the procedural iris and splash assets.
