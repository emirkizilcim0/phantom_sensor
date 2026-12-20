# Transfer 30 | Wide choices inside one funnel

**20 December 2026 · Both evaluation gates failed.** Keep the current Pygame model. Training and evaluation finished on 432 never-seen walks in 54 new simulated buildings. All first estimates stayed in the original Pygame T26 sector and all three recommendations remained distinct. The model made 87 switches of at least 2.4 m. The median displacement was 4.24 m on each split. No deployment files were changed.

[Methods and reproduction](METHODS.md) · [Review protocol](REVIEW_PROTOCOL.md) · [All 432 walks](walks.csv) · [Independent checks](../../../slam_out/v6_next/transfer_30/checks.json)

## Main results

The baseline uses T24 recommendations and one T26 funnel. Both systems see the same observations. Each walk contains one hidden person. These are conditional localization tests, separate from detection and tracking performance.

| Metric | Ordinary baseline | Ordinary T30 | Matched baseline | Matched T30 |
|---|---:|---:|---:|---:|
| Walks | 288 | 288 | 144 | 144 |
| Errors above 6 m | 72 (25.0%) | 70 (24.3%) | 52 (36.1%) | 51 (35.4%) |
| First within 2 m | 94 (32.6%) | 89 (30.9%) | 34 (23.6%) | 31 (21.5%) |
| Clear first point within 2 m | 83 | 79 | 21 | 24 |
| First point with >30 cm clearance | 79.5% | 79.2% | 66.0% | 77.8% |
| Any of three within 2 m | 60.4% | 60.1% | 50.0% | 51.4% |
| True walker inside funnel | 61.8% | 61.8% | 56.9% | 56.9% |
| Median error | 3.22 m | 3.36 m | 3.94 m | 4.23 m |
| P90 error | 7.60 m | 7.46 m | 8.62 m | 8.69 m |

![Paired building comparison](comparison.png)

* Ordinary buildings had 54 switches, 12 rescues and 10 new errors over 6 m. The reduction was 0.69 percentage points (95% interval −3.82 to +4.86), below the 2-point requirement. Five first hits were gained and ten lost. Excluding the strongest building left zero net rescues.
* Matched buildings had 33 switches, nine rescues and eight new errors over 6 m. The reduction was 0.69 points (−7.64 to +9.72). Five first hits were gained and eight lost. Excluding the strongest building left three more large errors.
* Only one of the 21 rescues ended within 2 m. Five existing first hits became errors over 6 m. The count of large errors alone hides that tradeoff.
* By window size (12, 12.5, 13 m), ordinary large-error rates went from 11.5%, 26.0%, 37.5% to 10.4%, 26.0%, 36.5%. Matched rates went from 35.4%, 22.9%, 50.0% to 27.1%, 35.4%, 43.8%. Each matched size has only six buildings.

## Independent review findings

The user relayed Claude's development review. We replicated 17 inward moves out of 17 for the initial choice. The subsequent locked rule used 80 development buildings. Of 138 development switches, 111 moved inward. With the same number of switches, Claude's rule chooses walks by the incumbent's distance from the candidate centroid and takes the innermost legal distant point. On development data T30 had nine more large errors and 35 more clear hits than that rule. Development results informed selection.

On the fresh sets 27 of 54 ordinary and 19 of 33 matched switches moved inward. The table gives **T30 minus the matched-count geometry rule**, in percentage points with 95% paired building intervals. Negative favors T30 only for the large-error row.

| Outcome | Ordinary | Range-matched |
|---|---:|---:|
| Error above 6 m | −1.39 [−5.56, +2.78] | +0.69 [−4.86, +6.94] |
| First within 2 m | +1.39 [−1.39, +4.51] | +2.08 [−0.69, +4.86] |
| Clear first hit | +1.39 [−2.08, +5.21] | +4.17 [0.00, +9.72] |
| First clearance | +4.51 [−2.78, +11.11] | +11.81 [−0.69, +26.41] |

The comparison leaves the selector's advantage over a geometry rule unresolved. With equal switch counts a learned geometry-only comparator had 66 ordinary and 44 matched large errors, and an expanded scan-plus-prior comparator had 67 and 51. The geometry-only comparator lost matched close hits (22 vs T30's 31). These controls inherit radio-informed proposals and sectors. They do not measure a system without Wi-Fi.

**Radio swaps.** Keeping all proposals and the sector fixed while swapping radio-derived selector evidence raised ordinary large errors by 3.13 points (0.35 to 6.25). The matched increase was 0.69 points (−7.64 to +8.33). On matched walks swapping partners changed 35 first decisions and raised the number of switches from 33 to 56. Swapping radio throughout the pipeline raised ordinary large errors by 8.33 points (4.17 to 12.85) but gave no clear matched effect. The evidence supports sensitivity to walk-specific Wi-Fi in ordinary buildings. Reliable directional localization and superiority over the geometry rule remain unproven.

**Geometry checks.** The runtime Pygame boundary adjustment predates T30. The historical unadjusted study sector would exclude one ordinary and three matched selected centers on exact edges. True containment classifications remained identical. The first scoring attempt stopped before metrics when the vectorized mask admitted a candidate outside Pygame's scalar predicate. We required both predicates, revalidated, and rescored with the original weights. An integer-grid check admitted another 39 ordinary and 48 matched candidates without changing any first choices. Keeping the incumbent on every switch would change three-region hits from 173 to 175 ordinary and from 74 to 70 matched. No universal backup rule won.

## Decision for the next experiment

The original walker was outside the funnel on 57 of 72 ordinary large errors and 39 of 52 matched large errors. **96 of 124 large errors already excluded the true location from the permitted search sector.** Even with the true answer, only 22 ordinary and 20 matched initial large errors had a legal distant alternative with clearance within 2 m. This is a diagnostic of available candidates, not a model result.

Before more rendering, use development missions to test a learned predictor of whether the current single funnel misses the person. Compare it against scan-only evidence and radio swaps. If it reliably identifies those misses, test whether an additional observation can replace an unreliable funnel while still showing one per person. Evaluate at equal search area and listening time and keep first-hit and clearance safeguards. Avoid another reranker inside the same fixed sector until that question is settled.

[Ordinary scores](../../../slam_out/v6_next/transfer_30/test_report.json) · [Matched scores](../../../slam_out/v6_next/transfer_30/matched_report.json) · [Development controls](../../../slam_out/v6_next/transfer_30/review_development.json) · [Ordinary controls](../../../slam_out/v6_next/transfer_30/review_test.json) · [Matched controls](../../../slam_out/v6_next/transfer_30/review_matched.json)
