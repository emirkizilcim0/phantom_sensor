# Transfer 10 · Protocol
Train a learned Wi-Fi reliability gate on independent simulated hidden walkers, improve the estimated standing clearance of centres, and penalize large predicted errors. Keep T9 test outcomes out of all training. Preserve Pygame and T9 files.

Use the T9 single stopped observation generator unchanged. First 24 feasible buildings from indices 5201–5299 train the gate. The first eight from 5301–5399 select settings. Additional scan training uses 160 from 5401–5699 plus T9 training layouts. First 24 from 5801–5899 are for a single fresh evaluation after locking models, thresholds and scripts. Check layout and window fingerprints. Use the same ten hidden walks with each of two separate single-Tx placements per building. No floor plan or empty measurement at inference.

Compare T9 as frozen against T10 gated, same T10 decoder with scan only and with unrestricted radio, and within-placement shuffled radio. Report first hit and any of three within 2 m (side-balanced), first median/P90, clearance >0.30 m and joint valid coverage. Evaluate paired 95% building-bootstrap intervals. Goals over T9 are higher valid-centre rate and lower first P90 while retaining first and any hit rates within 3 points. Claim a reliable gate benefit only with positive paired support for improved first hits or reduced P90 over unrestricted radio, reporting both. Retain all test cases. No automatic promotion.
## Pre-test amendment

Final validation choice supersedes the local-only experiment below. Local shifts rarely improved actual clearance. Return to the original global decoder with a moderate clearance weight and explicit validation penalties for failing to gain five points of clearance and losing over three points of coverage or first hits. Both earlier attempts are archived. Test rooms still ungenerated.

The initial validation-only configuration was archived in initial/. A strong global preference for standing clearance lost 16 percentage points of validation coverage. Before test generation, limit clearance adjustments to adjacent grid cells (including diagonals), use the original scan bias globally and score validation utility with an explicit penalty for losses above three points. Retain all test rules and use only the new locked settings on the test set.

