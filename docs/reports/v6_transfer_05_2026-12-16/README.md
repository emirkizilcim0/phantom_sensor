# Transfer 05: temporal Wi-Fi localization of a moving hidden person (16 Dec 2026, simulation pilot)

**Result: the model improvements are not Wi-Fi.** On 12 new buildings (2,864 time-ordered missions, scored once):

| method | first guess within 2 m of the person now |
|---|---|
| map only | 31.3% |
| temporal Wi-Fi model + learned trust | 34.2% (+2.9 points, CI −6.7 to +13.9) |
| same model, Wi-Fi shuffled within the room | 34.1% |
| same model, simulated person removed | 36.9% |
| planted location cue (does the learner work?) | 53.3% |

- **The frozen rule (+3 points over map AND over shuffled, with CIs above 0) FAILED.** The small gain over the map comes from a geometry prior the network learned, not from the person's Wi-Fi signature. History of earlier listens did not help either: corrupting it changed nothing.
- **What was built:**
  - genuine time-ordered missions in which the person walks hidden paths between listens (checked against every LiDAR scan);
  - a causal temporal network with learned trust;
  - a learned validity model for search centres: physically valid centres rose from 36% to 47%, but it hurts the first guess, so it stays an experimental option;
  - an opt-in Pygame integration: `python slam/robot_rx_pygame.py --t5-locator` (key L), marked EXPERIMENTAL.

**Details:** [Results](../../../slam_out/v6_next/transfer_05/RESULTS.md) · [Protocol](../../../slam_out/v6_next/transfer_05/PROTOCOL.md) · [Reproduction](../../../slam_out/v6_next/transfer_05/REPRODUCTION.md) · [Handoff](CLAUDE_HANDOFF.md)
