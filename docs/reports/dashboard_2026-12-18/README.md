# Robot Rx dashboard

Run `python -B slam/robot_rx_pygame.py` from the repository root. The original search remains selected at startup. Use `--search-model mobile` to start with Transfer 12 or `--on-field 0` to start empty. Use the default multi-person system for comparisons.

![Search and model decisions](dashboard.png)

## Operator guide

- Drive with WASD or the arrows. Stop for at least four seconds of simulated listening. The packet counter shows progress. Use H to rotate, +/− to zoom and Space to pause. G keeps the original automatic look action.
- F1 selects T10 (gated), F2 T11 (temporal), F3 T12 (mobile), F4 Original. Click a model row or header button to switch using the same observation. T11 gets up to eight seconds per stop. T12 keeps up to three stops, replacing the current stop as new observations arrive. Drive between stops. A gap over 20 seconds between observations clears earlier evidence. Clear stops restarts listening.
- The orange funnel shows angular and distance bounds. Numbered circles are recommended 2 m search regions. Distances refer to the robot. The upper card follows the active tracker and search policy. An existing hidden track can take priority over a standalone first proposal. Multiple tracks and recent visible tracks take priority over search assistance.
- Model only shows the standalone first candidate assuming occupancy, even if its alert is off. T10 and T12 share a walking alert. T11 uses temporal activity. Alert scores and learned Wi-Fi weights are not coordinate confidence. Error is point-to-person distance for a single simulated person with truth visible. M opens the [original signal plots](pygame.png).
- T hides or reveals simulated truth. V enters presentation mode with truth, errors and editor hidden. Heatmap and Stops control map layers.

![Editing the people in the scenario](people.png)

## People

Choose Add person, a behavior and a green floor location. A walk needs at least 0.8 m of clear path. Select a person's marker or Move to reposition. Right-click a marker to remove it, or right-click during placement to cancel. Click a row's behavior to cycle Walk, Still and Breathe. Opening People reveals simulation truth. Editing resumes play, disables scheduled arrivals and resets radio search history. Tracker memory can persist after removal. Scripted demo scenes disable manual placement.

Up to four slots are available by default. Walking follows a short reversing patrol. Breathe approximates motion with a 6 mm oscillation. The editor checks initial separation and static clearance but does not prevent later encounters. Transfer search heads target a single hidden walker. Multiple people remain a tracker scenario. No model was retrained.

## Verification

Run `python -B simulation/v6next/verify_dashboard.py` for recorded replay and screenshots, or add `--live` to exercise the Sionna worker before and after scene edits. Run `python -B simulation/v6next/t6_checks.py` for search policy regressions. The stop-history check uses repeated input with synthetic time and pose changes. These are integration checks, not localization benchmarks.
