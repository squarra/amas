Capture rate ±95% CI (mean steps). 2 pursuers vs 1 evaders, 100 episodes, seeds 0–99, radius 3, max steps 200

| pursuer \ evader | random | greedy | genetic | minimax | mean | worst |
|---|---|---|---|---|---|---|
| minimax | 96%±4% (42) | 87%±7% (82) | 82%±8% (99) | 85%±7% (92) | 88% | 82% |
| genetic | 95%±4% (46) | 81%±8% (98) | 84%±7% (95) | 83%±7% (89) | 86% | 81% |
| greedy | 97%±3% (41) | 80%±8% (97) | 73%±9% (114) | 80%±8% (98) | 82% | 73% |
| random | 79%±8% (90) | 4%±4% (195) | 5%±4% (194) | 5%±4% (195) | 23% | 4% |

| evader | mean escape | worst escape |
|---|---|---|
| genetic | 39% | 16% |
| greedy | 37% | 13% |
| minimax | 37% | 15% |
| random | 8% | 3% |
