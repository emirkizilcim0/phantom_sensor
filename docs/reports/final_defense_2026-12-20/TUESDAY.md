# Tuesday | The talk in five minutes

**Opening, 30 seconds**  
“If I show a dot behind a wall, how do I know the robot detected someone there? Perhaps it remembers a person who disappeared a second ago. Perhaps the map leaves only one likely hiding place. I built Phantom Sensor to separate those explanations from the contribution of Wi-Fi.”

## 0:30 to 1:15 | What I built

“One fixed transmitter sends packets to one receiver on a simulated robot. LiDAR builds the map as the robot moves. The robot stops to listen to changes in Wi-Fi. The person wears no tag. There is no supplied floor plan or empty-room calibration. The interface separates a tracked person from a suggested area to investigate.”

## 1:15 to 2:00 | What worked

“On the earlier multi-person simulation, the tracker recovered 92% of visible people in the two-to-four-person evaluation. In a separate experiment, a dedicated radio model detected 511 of 540 occupied missions and raised nine alarms in 144 empty ones. Those were three ten-second listens with favorable simulated empty rooms. The demo uses a different tracker and shorter windows.”

## 2:00 to 3:00 | Show the system

Use F3 Orbit (default). Stop for four simulated seconds. Point out the ranked circles if an alert appears. Move about a meter and repeat. For the third stop, turn a right angle and move another meter. If time is short, use the recorded one-stop miss on the report cover and explain why the activity score can be high while the location is wrong.

## 3:00 to 4:15 | The important experiment

“I evaluated Orbit on 192 walks in 24 unseen simulated buildings. The median error went from 4.17 meters for Pulse to 3.03 for Orbit. The first suggestion was within two meters on about a third of walks. Checking all three gave roughly sixty percent coverage. Staying in place also helped, so the experiment did not establish a reliable improvement in first hits from moving alone.”

## 4:15 to 5:00 | Close

“My contribution is a working simulated search assistant and a way to test where its information comes from. It helps prioritize where to look. It cannot reliably pinpoint a person who has always been behind a wall. Next I will measure the real receiver, repeat the controls and test separate buildings before making a hardware claim.”

---

# Live demonstration | Show the evidence

From the project root run `python -B slam/robot_rx_pygame.py`. Start before your speaking slot. Keep the recorded Orbit example available offline. If you use it, identify it as a recorded validation scene.

| Step | What to do | What to say |
|---|---|---|
| 1 | Start in ordinary air with a person visible. Use T for truth and V for presentation. | “Truth is available to the evaluator. I can hide it without hiding the estimates.” |
| 2 | Drive with WASD. Stop completely. Press M to view signals. | “The scanner and the radio answer different questions. The receiver collects amplitude while stopped.” |
| 3 | Keep F3 selected. Complete three 400-packet listens with movement between stops. If possible use an L route. | “Four seconds means simulated time. We wait for the packet count. This demonstration is interactive, so it is not a benchmark replay.” |
| 4 | Point out the estimated distance, sector and numbered circles. | “One funnel belongs to one track or a provisional search alert. These three points are alternatives for one person.” |
| 5 | Reveal truth. If there is a miss, explain it. | “The sector can be wrong. A good distance estimate can still point through the wrong wall.” |
| 6 | Use C to change the condition and 0 to 4 to change people. | “This evaluates a different difficulty. Visible tracking does not imply hidden multi-person localization.” |

**Useful keys** | Space pauses. H rotates the view. Plus and minus zoom. B changes map brightness. F9 shows performance. F1 Pulse, F2 Echo, F3 Orbit, F4 Origin, F5 Lunar. A cold start may take time.

## If a result does not appear

Check the selected search mode, stop count, packet progress and alert state. A missing detection is a valid possible outcome. Do not imply a predicted point was obtained from the run if the screenshot came from a replay. If time runs out, switch openly to the report cover and use the benchmark figures.

**Before leaving home** | Confirm the weights and caches are on the presentation machine. Carry the full PDF, this guide and the recorded screenshots offline. Rehearse without Wi-Fi access to the internet if the venue is uncertain.

---

# Questions worth rehearsing

**Did you really see through a wall?**  
The simulator modeled a person affecting radio propagation. LiDAR did not see that person in the strict hidden trials. The system made search predictions with substantial uncertainty. We have no completed physical robot experiment.

**Is your accuracy 95%, 67% or 34%?**  
They measure different things. B3c detected 94.6% of occupied missions with 6.25% false alarms. T01 reached 67.1% on a binary side task with a strong map baseline. Orbit on T12 reached 33.3% for its first point and 60.4% for any of three, balancing the two sides. No overall percentage combines them.

**How do you know Wi-Fi matters?**  
I compared the same prediction pipeline with the correct radio and with measurements from another walk in the same room. T19 range mean absolute error rose from 0.85 to 1.07 m after swapping. In T28 the ordinary sector advantage mostly disappeared when endpoint distances were matched.

**Why did you run 31 Transfers?**  
They test different explanations. First the map prior, then the motion cue, then search area and risk, then direction, timing and recovery. Failed tests prevented optimistic changes from entering the demonstration.

**Why not make the funnel narrower?**  
In T14, simply squeezing the sector reduced coverage from 64.8% to 54.7%. Two separated sectors can cover alternatives at the same area, but Orbit also offers blue priority cells. I report area and misses alongside coverage.

**Is this the first system in the world?**  
I would not claim that. Through-wall sensing and single-link tracking already exist. I can defend the combination of a moving single receiver, online mapping, no empty reference and controlled tests of what Wi-Fi actually adds. See the full report's prior-work comparison.

**Can it be used for rescue? Why stop here?**  
It is an experimental search aid. We cannot use a negative result to declare a room safe. The final correction proposals could recover at most nine ordinary walks, fewer than the fifteen needed. Real data and better direction hypotheses are more informative next steps than repeating that training run.

---

# Why Orbit? | Technical defense

**Why did you choose T12 after T31?**  
“I chose Orbit because it starts with one listen and updates as the robot moves. It has a measured advantage in typical point error versus Pulse. Later experiments tested other objectives such as sector coverage and miss recovery. T31 is a correction policy for another branch. It does not supersede Orbit.”

**What did you contribute technically?**  
“I registered observations made at different poses in a common frame. A learned spatial memory shifts past evidence and updates it with the current scan, radio evidence and elapsed time. I tested the same walk at the same final observation with and without history. I also evaluated multiple possible locations instead of hiding the ambiguity.”

**Did your primary test pass?**  
“No. The median improved, but the first-hit interval versus Pulse included zero. Against three stationary listens the gain was only 1.15 percentage points, with a 95% interval from -4.58 to +7.14. The stationary comparison includes different early scans. My conclusion is limited to performance on this benchmark.”

**Could you do just as well with two stops?**  
“Possibly. Using only the last two achieved 35.1% first hits versus 33.3% with all three. Three gave the better median, 3.03 versus 3.42 m. The two-stop analysis was exploratory, so I did not select a winner on the test set.”

**Why is the displayed alert near 100% if the point is wrong?**  
“A motion alert and a correct coordinate are different predictions. Pulse and Orbit share an activity alert. The combined view can prioritize a tracker estimate over the standalone search point. These scores are not calibrated probabilities of a 2 m hit.”

**What makes this more than a demo?**  
“The same evidence is evaluated against a scan-only model, a single listen, multiple stationary listens and shuffled earlier radio. Layouts are separated and whole buildings are resampled. I documented the timing defect and the negative results. Someone else can inspect the weights, rerun the arithmetic and challenge the explanation.”
