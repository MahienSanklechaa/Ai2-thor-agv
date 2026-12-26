# Navigation in AI2-THOR with optical flow and incremental planning

Small experiments on moving a simulated robot through a room in [AI2-THOR](https://ai2thor.allenai.org/).

| File | What it does |
|---|---|
| `subTask-1/main.py` | Lucas-Kanade optical flow written by hand with NumPy, tested on a video |
| `subTask-1/sparse-starter.py` | The same task with OpenCV's Lucas-Kanade, for comparison |
| `subtask-2/sub-2-DstarLite.py` | D* Lite planner that repairs its path when a move is blocked |
| `subtask-2/sub-2-A_star.py` | A* baseline. Moves by teleporting from cell to cell |
| `subtask-2/improved_sub_2.py` | Drives to a target and uses optical flow to help avoid obstacles |
| `ex/sub-2-RRT_star.py` | RRT* baseline |
| `ex/trial_ai2thor.py` | First version of the optical flow robot |
| `planner_benchmark.py` | Times the D* Lite repairs and checks the paths. Needs only NumPy |

## D* Lite planner

```mermaid
flowchart LR
  A[Reachable cells<br/>from AI2-THOR] --> B[Grid graph]
  B --> C[D* Lite plans<br/>from goal to robot]
  C --> D[Turn or move<br/>one step]
  D -->|move worked| C
  D -->|move blocked| E[Block that edge<br/>and repair the path]
  E --> C
```

When a move fails, the planner updates only the affected cells and does not plan again from the start.

**Benchmark:** 100 random grid maps with about 350 cells and 447 blocked edges. Every repaired path had the same cost as Dijkstra's shortest path. A repair took about 0.5 ms on average, and planning from scratch took about 2.4 ms. These maps are random grids, not AI2-THOR rooms, and the times depend on the computer.

## Optical flow robot

1. Track up to 100 corners between two frames with Lucas-Kanade (OpenCV).
2. Estimate the Focus of Expansion, the image point that the motion spreads out from, with least squares.
3. When an obstacle is near and the target is over 3 m away, use the flow to choose the direction. Otherwise, turn towards the target.

## Limits
- The robot reads its own position, the target's position and the reachable cells from the simulator. It does **not** navigate by camera alone.
- The optical flow robot teleports to a reachable cell nearer the target when it gets stuck.
- The planner and the optical flow robot are separate scripts.
- Everything was written for one room, `FloorPlan1`.

## Run it
```bash
pip install ai2thor numpy opencv-python
python subTask-1/main.py
python subtask-2/sub-2-DstarLite.py
python planner_benchmark.py
```
Run these from the main folder.
