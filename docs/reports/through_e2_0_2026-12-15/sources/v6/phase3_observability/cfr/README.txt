13 Dec 2026 - cache-key collision (found by the user's reviewer). convergence() saved conv_{link}_{rays}_{seed}.npz
without the configuration, so configuration G (19:07:52-19:20:02) overwrote configuration E's files (19:01-19:06).
ALL 72 files in this folder are configuration G ("G centreline d10 muscle cross-plates + edge diffraction",
v6-centreline-2, 0.5 s segments): recomputing the statistics from them reproduces G's convergence.jsonl records
exactly (max relative difference 0.0 over 144 windows) and does not reproduce E's. E's raw CFRs are lost; E's
convergence.jsonl records were computed in-process before saving and are re-checked by an independent re-render with
collision-free keys (cfr_v2/). Files here are kept unchanged.
