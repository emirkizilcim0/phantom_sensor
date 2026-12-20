# Tuesday | The talk in five minutes

**Opening, 30 seconds**  
“If I show a dot behind a wall, how do I know the robot detected someone there? Perhaps it remembers a person who disappeared a second ago. Perhaps the map leaves only one likely hiding place. I built Kiroshi Optics to separate those explanations from the contribution of Wi-Fi.”

## 0:30 to 1:15 | What I built

“One fixed transmitter sends packets to one receiver on a simulated robot. LiDAR builds the map as the robot moves. The robot stops to listen to changes in Wi-Fi. The person wears no tag. There is no supplied floor plan or empty-room calibration. The interface separates a tracked person from a suggested area to investigate.”

## 1:15 to 2:00 | What worked

“On the earlier multi-person simulation, the tracker recovered 92% of visible people in the two-to-four-person evaluation. In a separate experiment, a dedicated radio model detected 511 of 540 occupied missions and raised nine alarms in 144 empty ones. Those were three ten-second listens with favorable simulated empty rooms. The demo uses a different tracker and shorter windows.”

## 2:00 to 3:00 | Show the system

Drive and stop. Point to the live activity indicator, show a visible track and open the model panel. Use the recorded Astra example if three stops would take too long. Ask the audience which circle they would inspect. Reveal truth only after explaining the prediction.

## 3:00 to 4:15 | The important experiment

“Giving a model the correct Wi-Fi reduced typical range error in one study. But several directions can have similar distances. On walks matched for distance, moving the receiver and staying still each got 93 of 256 directions within 45 degrees. On another ordinary test, our first point was within two meters about a third of the time. Considering all three raised coverage to about two thirds.”

## 4:15 to 5:00 | Close

“My contribution is a working simulated search assistant and a way to test where its information comes from. It helps prioritize where to look. It cannot reliably pinpoint a person who has always been behind a wall. Next I will measure the real receiver, repeat the controls and test separate buildings before making a hardware claim.”

---

# Live demonstration | Show the evidence

From the project root run `python -B slam/robot_rx_pygame.py`. Start before your speaking slot. Keep the recorded Astra example available offline. If you use it, identify it as a recorded validation scene.

| Step | What to do | What to say |
|---|---|---|
| 1 | Start in ordinary air with a person visible. Use T for truth and V for presentation. | “Truth is available to the evaluator. I can hide it without hiding the estimates.” |
| 2 | Drive with WASD. Stop completely. Press M to view signals. | “The scanner and the radio answer different questions. The receiver collects amplitude while stopped.” |
| 3 | Keep F5 selected. Complete three 400-packet listens with movement between stops. If possible use an L route. | “Four seconds means simulated time. We wait for the packet count. This demonstration is interactive, so it is not a benchmark replay.” |
| 4 | Point out the estimated distance, sector and numbered circles. | “One funnel belongs to one track or a provisional search alert. These three points are alternatives for one person.” |
| 5 | Reveal truth. If there is a miss, explain it. | “The sector can be wrong. A good distance estimate can still point through the wrong wall.” |
| 6 | Use C to change the condition and 0 to 4 to change people. | “This evaluates a different difficulty. Visible tracking does not imply hidden multi-person localization.” |

**Useful keys** | Space pauses. H rotates the view. Plus and minus zoom. B changes map brightness. F9 shows performance. F1 Pulse, F2 Echo, F3 Orbit, F4 Origin, F5 Astra. A cold start may take time.

## If a result does not appear

Check the selected search mode, stop count, packet progress and alert state. A missing detection is a valid possible outcome. Do not imply a predicted point was obtained from the run if the screenshot came from a replay. If time runs out, switch openly to the report cover and use the benchmark figures.

**Before leaving home** | Confirm the weights and caches are on the presentation machine. Carry the full PDF, this guide and the recorded screenshots offline. Rehearse without Wi-Fi access to the internet if the venue is uncertain.

---

# Questions worth rehearsing

**Did you really see through a wall?**  
The simulator modeled a person affecting radio propagation. LiDAR did not see that person in the strict hidden trials. The system made search predictions with substantial uncertainty. We have no completed physical robot experiment.

**Is your accuracy 95%, 67% or 34%?**  
They measure different things. B3c detected 94.6% of occupied missions with 6.25% false alarms. T01 reached 67.1% on a binary side task with a strong map baseline. Astra on T28 placed its first center within 2 m on 34.4% of ordinary walks and at least one of three on 64.9%. No overall percentage combines them.

**How do you know Wi-Fi matters?**  
I compared the same prediction pipeline with the correct radio and with measurements from another walk in the same room. T19 range mean absolute error rose from 0.85 to 1.07 m after swapping. In T28 the ordinary sector advantage mostly disappeared when endpoint distances were matched.

**Why did you run 31 Transfers?**  
They test different explanations. First the map prior, then the motion cue, then search area and risk, then direction, timing and recovery. Failed tests prevented optimistic changes from entering the demonstration.

**Why not make the funnel narrower?**  
In T14, simply squeezing the sector reduced coverage from 64.8% to 54.7%. Two separated sectors can cover alternatives at the same area, but the current UI uses one per person. I report area and misses alongside coverage.

**Is this the first system in the world?**  
I would not claim that. Through-wall sensing and single-link tracking already exist. I can defend the combination of a moving single receiver, online mapping, no empty reference and controlled tests of what Wi-Fi actually adds. See the full report's prior-work comparison.

**Can it be used for rescue? Why stop here?**  
It is an experimental search aid. We cannot use a negative result to declare a room safe. The final correction proposals could recover at most nine ordinary walks, fewer than the fifteen needed. Real data and better direction hypotheses are more informative next steps than repeating that training run.
