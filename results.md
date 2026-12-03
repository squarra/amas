Capture rate ±95% CI (mean steps). 3 pursuers vs 1 evaders, 100 episodes, seeds 0–99, radius 3, max steps 200

| pursuer \ evader | random | greedy | genetic | mean | worst |
|---|---|---|---|---|---|
| greedy | 99%±2% (17) | 96%±4% (52) | 94%±5% (62) | 96% | 94% |
| genetic | 98%±3% (18) | 95%±4% (46) | 92%±5% (62) | 95% | 92% |
| astar | 99%±2% (18) | 89%±6% (56) | 96%±4% (51) | 95% | 89% |
| random | 87%±7% (69) | 8%±5% (190) | 7%±5% (190) | 34% | 7% |

| evader | mean escape | worst escape |
|---|---|---|
| greedy | 28% | 4% |
| genetic | 28% | 4% |
| random | 4% | 1% |
