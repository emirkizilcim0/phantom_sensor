# Heatmap contours vs the F5 funnel: decision rule

Written 20 December 2026, before any comparison was computed.

## Question

Should the simulator show the T26 probability heatmap as the main search display (contours around the most likely cells) instead of the single funnel?

## Data

Saved predictions of the deployed configuration (T26 posterior, T24 first point, T26 single funnel):

* `slam_out/v6_next/transfer_26/test_predictions.npz`: 288 ordinary walks in 36 buildings.
* `slam_out/v6_next/transfer_26/matched_predictions.npz`: 144 range-matched walks in 18 buildings.

These buildings were already used for the T26 decision. The heatmap method below has no tuned parameters, but this is a re-analysis of scored data, not a fresh test.

## Methods compared

* **Funnel:** the saved `single` sector. It is the one F5 shows, with the same area per walk as the T24/T19 adaptive sector.
* **Hot cells at equal area:** take the T26 polar cells (14 rings × 0.5 m, 72 × 5°) in order of probability per square metre. Add whole cells while the total area stays at or below that walk's funnel area. The region may be any shape, including two separate blobs.

Containment means the walker's final position lies inside the region. This is the same target T26 used.

## Rule

* **Adopt** the heatmap as the main display if:
  * on ordinary walks, hot cells minus funnel containment is above 0, with a 95% paired bootstrap lower bound above 0. The bootstrap resamples whole buildings (8 walks each), 5,000 draws, seed 2600 as in T26;
  * and on matched walks the point estimate is not below 0.
* **Otherwise** keep the funnel as the main display and leave the heatmap as the optional layer.

## Reported but not deciding

* How often the regions holding 50% and 80% of the predicted probability actually contain the walker (calibration), and their areas.
* How often the equal-area hot cells form more than one blob.
