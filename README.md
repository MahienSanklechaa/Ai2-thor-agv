# Autonomous Navigation via Asymptotic RRTx and Visual Feature Expansion in Dynamic Worlds

An advanced two-tier autonomous navigation framework developed within the AI2-THOR simulation environment. This repository implements an integrated system capable of both global trajectory optimization and real-time vision-based navigation. The architecture features an asymptotic, dynamic RRTx planner for live graph rewiring, paired with a local reactive computer vision pipeline utilizing a custom, manually implemented Lucas-Kanade optical flow and Focus of Expansion (FOE) estimation to bypass partial observability constraints.

---

## 🎯 Project Framework Overview

The project is structured into two distinct operational levels designed to evaluate global graph resilience and local vision-driven reactive control:

### 🔹 LEVEL 1: NAVIGATION WITH A DYNAMIC WORLD
* **Objective:** Navigate the agent from its start location to the goal location in a given map.
* **Map Access:** The agent is given access to the environment’s map/automap or an equivalent global layout view provided by the simulator setup.
* **Planning Requirement:** Navigation must use **RRTx** as the motion planner to compute and update the route.
* **Dynamic Elements:** The environment is not static. During navigation, the agent may encounter dynamic obstacles (e.g., moving entities) and/or state changes in the map such as doors opening/closing or becoming blocked/unblocked.
* **Online Re-planning:** The agent must handle these changes online, meaning it should be able to re-plan and continue toward the goal without restarting.
* **Output Expectations:** A working navigation pipeline that reaches the goal reliably along with clear logging/visualization showing the agent’s path and how it adapts when the environment changes.

### 🔹 LEVEL 2: PARTIAL OBSERVABILITY + ONLINE RE-PLANNING
* **Objective:** Reach the goal in Level 2 without access to the global map.
* **Map Restriction:** The global map/automap is no longer provided. The agent must navigate using only its on-board observations, such as the available visual buffers and game variables exposed by the simulator.
* **Planning Requirement:** The system must still use **RRTx** for planning and online re-planning.
* **Dynamic Adaptation:** Includes dynamic obstacles and/or doors/state-changes similar to Level 1. Since the global map is unavailable, the system must explore, build enough internal representation to navigate, and continuously adapt its plan as the world changes.
* **Output Expectations:** A working pipeline demonstrating evidence that the agent adapts to dynamic changes, such as re-routing when a corridor becomes blocked.

---

## 🏗️ Repository Architecture

The project components are organized into the following scripts, separating core navigation tasks, baseline evaluations, and vision tracking setups:

* **`main.py`**: The primary script designed for pipeline execution, managing simulator connections and agent initialization.
* **`improved_sub_2.py`**: The primary pipeline for Level 2 that combines localized path-planning with live camera feedback loops.
* **`sub-2-RRTx.py`**: The core implementation of the RRTx incremental repair motion planner handling edge-blocking and cost propagation.
* **`trial_ai2thor.py`**: A dedicated vision tracking framework utilizing live visual buffers and camera stream buffers to compute environment metrics.
* **`sub-2-A_star.py`**: A grid-based pathfinding baseline script using the classic A* search algorithm for comparison.
* **`sub-2-RRT_star.py`**: A sampling-based baseline script implementing standard static RRT* path generation.

---

## 📉 Core Methodologies & Algorithms

### 1. Asymptotic Dynamic Graph Repair (RRTx)
The `sub-2-RRTx.py` script implements an incremental repair planner on a geometric graph to handle unexpected workspace changes instantly:
* **Vertex Cost Propagation:** Maintains explicit `g` (cost-to-go) and `rhs` (lookahead cost) values across nodes, using a priority queue to manage inconsistent states.
* **Dynamic Edge Cost Updates:** When a movement fails or a collision is registered, the planner invokes `planner.block_edge(u, v)`, setting the local edge weight to infinity.
* **Instant Rerouting:** Instead of rebuilding the tree from scratch, the algorithm propagates the graph changes backward through the tree, repairing the optimal policy loop under a 0.1-second threshold.

### 2. Manual Lucas-Kanade Optical Flow & Focus of Expansion (FOE)
For partially observable setups where map metadata is unavailable, the agent shifts to a local reactive vision system implemented across `trial_ai2thor.py` and `improved_sub_2.py`:
* **Manual Feature Tracking:** Captures sequential visual frames via `get_frame()` and evaluates pixel displacement using a manual implementation of Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`). It isolates moving elements by tracking velocity fields across consecutive matrices.
* **Egomotion & Looming Detection:** Spatially filters small noise vectors out to isolate expanding threats using an optimization mask.
* **FOE Estimation:** Evaluates the Focus of Expansion by mapping a line through old and new pixel vectors and solving a least-squares linear system via `np.linalg.lstsq()`.
* **Potential Field Steering:** Feeds the estimated FOE into `compute_potential_field()`, blending attractive vectors pulling towards targets with repulsive forces pushing away from expanding obstacle hazards.

---

## ⚙️ Setup and Installation

### Dependencies
Ensure the necessary libraries are configured in your Python environment:

```bash
pip install ai2thor numpy opencv-python