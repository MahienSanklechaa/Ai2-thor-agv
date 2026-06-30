from ai2thor.controller import Controller
import numpy as np
import random
import time
import heapq
import cv2

# --- slow down simulation so you can see it ---
STEP_DELAY = 0.25  # seconds (try 0.10 to 0.40)

# --- accuracy / stopping ---
REACH_THRESH_RAW = 0.60  # Stop when bot is within this distance to RAW object (x,z)
WAIT_ON_REACH_SEC = 5

# --- debug image saving ---
SAVE_DEBUG_EVERY = 5  # save image every N steps (0 disables)

# Initialize AI2-THOR to load a scene;
controller = Controller(scene="FloorPlan1", width=300, height=300, renderDepthImage=False)

# selecting a random object as target
event = controller.step(action="Pass")
objects = event.metadata["objects"]

# Get reachable positions for teleportation
event = controller.step(action="GetReachablePositions")
reachable_positions = event.metadata["actionReturn"]
print(f"Reachable positions: {len(reachable_positions)} points available")

# --- (D) Filter target objects to reduce unreachable/weird targets ---
# Prefer objects closer to the floor; many unreachable targets are on counters/shelves etc.
filtered_objects = [o for o in objects if ("position" in o and o["position"]["y"] < 1.2)]
if objects:
    target_obj = random.choice(filtered_objects) if filtered_objects else random.choice(objects)
    raw_target_coords = np.array([target_obj["position"]["x"], target_obj["position"]["z"]], dtype=float)
    print(f"Targeting random object. '{target_obj['objectType']}' at RAW: {raw_target_coords}")
else:
    target_obj = None
    raw_target_coords = np.array([2.0, 2.0], dtype=float)
    print("No objects found, using fallback RAW target:", raw_target_coords)

# --- (A) Snap object target to nearest reachable nav position ---
# This prevents "tries forever" when object center isn't on navmesh.
def snap_to_reachable(target_xz, reachable_positions):
    if not reachable_positions:
        return target_xz
    best = min(
        reachable_positions,
        key=lambda p: np.linalg.norm(np.array([p["x"], p["z"]], dtype=float) - target_xz)
    )
    return np.array([best["x"], best["z"]], dtype=float)

snapped_target_coords = snap_to_reachable(raw_target_coords, reachable_positions)
print("Snapped target to reachable:", snapped_target_coords)

# Moves the agent to (x=0.0, z=1.5, y=0.9).
#Saves the starting position.
#Computes initial distance to the target.
event = controller.step(action="Teleport", x=0.0, z=1.5, y=0.9)
start_pos = np.array([event.metadata["agent"]["position"]["x"], event.metadata["agent"]["position"]["z"]], dtype=float)
print(f"Starting position: {start_pos}, Initial snapped distance: {np.linalg.norm(start_pos - snapped_target_coords):.2f}")

#returns grascalw image of frame;
def get_frame(controller):
    event = controller.step(action="Pass")
    return cv2.cvtColor(event.frame, cv2.COLOR_RGB2GRAY), event.frame

# ---------- A* plumbing over reachable grid ----------
def infer_grid_size(reachable_positions, fallback=0.25):
    if not reachable_positions or len(reachable_positions) < 10:
        return fallback
    xs = sorted(set(round(p["x"], 4) for p in reachable_positions))
    zs = sorted(set(round(p["z"], 4) for p in reachable_positions))

    def min_positive_step(vals):
        diffs = []
        for i in range(1, len(vals)):
            d = vals[i] - vals[i - 1]
            if d > 1e-3:
                diffs.append(d)
        return min(diffs) if diffs else None

    sx = min_positive_step(xs)
    sz = min_positive_step(zs)
    step = min([v for v in [sx, sz] if v is not None], default=None)
    if step is None:
        return fallback
    return float(round(step, 2))

GRID = infer_grid_size(reachable_positions, fallback=0.25)
print("Inferred gridSize:", GRID)

def pos_to_key(x, z, grid=GRID):
    return (int(round(x / grid)), int(round(z / grid)))

# Build node map: key -> (x,z,y)
nodes = {}
for p in reachable_positions:
    k = pos_to_key(p["x"], p["z"])
    if k not in nodes:
        nodes[k] = (float(p["x"]), float(p["z"]), float(p.get("y", 0.0)))

def nearest_key(xz):
    tx, tz = float(xz[0]), float(xz[1])
    best_k = None
    best_d = 1e18
    for k, (x, z, _) in nodes.items():
        d = (x - tx) ** 2 + (z - tz) ** 2
        if d < best_d:
            best_d = d
            best_k = k
    return best_k

def key_to_xyz(k):
    x, z, y = nodes[k]
    return x, y, z

# 4-neighborhood (grid)
NEIGH_OFFSETS = [(1,0), (-1,0), (0,1), (0,-1)]

def neighbors(k, blocked_edges):
    for dx, dz in NEIGH_OFFSETS:
        nk = (k[0] + dx, k[1] + dz)
        if nk in nodes:
            e = frozenset((k, nk))
            if e in blocked_edges:
                continue
            yield nk

def heuristic(a, b):
    ax, az, _ = nodes[a]
    bx, bz, _ = nodes[b]
    return np.hypot(ax - bx, az - bz)

def astar(start_k, goal_k, blocked_edges):
    if start_k not in nodes or goal_k not in nodes:
        return None

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start_k, goal_k), 0.0, start_k))

    came_from = {}
    gscore = {start_k: 0.0}
    closed = set()

    while open_heap:
        f, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal_k:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        closed.add(cur)

        for nk in neighbors(cur, blocked_edges):
            tentative = g + GRID
            if nk not in gscore or tentative < gscore[nk]:
                gscore[nk] = tentative
                came_from[nk] = cur
                heapq.heappush(open_heap, (tentative + heuristic(nk, goal_k), tentative, nk))

    return None

# ---------- Main loop (A* + TELEPORT FOLLOWER) ----------
prev_frame, _ = get_frame(controller)

start_k = nearest_key(start_pos)
goal_k = nearest_key(snapped_target_coords)

blocked_edges = set()
path = astar(start_k, goal_k, blocked_edges)

if path is None:
    print("A*: No path found to goal. Stopping.")
    controller.stop()
    raise SystemExit

print(f"A*: path length = {len(path)} nodes (~{(len(path)-1)*GRID:.2f}m)")

path_i = 0
max_steps = 2000
step = 0

while step < max_steps:
    # current state
    cur_xz = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                       controller.last_event.metadata["agent"]["position"]["z"]], dtype=float)

    raw_dist = float(np.linalg.norm(cur_xz - raw_target_coords))

    # --- stop condition based on RAW object position ---
    if raw_dist < REACH_THRESH_RAW:
        if target_obj is not None:
            print(f"Target ({target_obj['objectType']}) reached! raw_dist={raw_dist:.3f}m")
        else:
            print(f"Target reached! raw_dist={raw_dist:.3f}m")
        time.sleep(WAIT_ON_REACH_SEC)
        break

    if path_i >= len(path) - 1:
        print("Reached snapped goal cell, but RAW target still farther than threshold.")
        time.sleep(WAIT_ON_REACH_SEC)
        break

    cur_k = nearest_key(cur_xz)
    next_k = path[path_i + 1]

    # --- TELEPORT to next cell (guaranteed progress) ---
    nx, ny, nz = key_to_xyz(next_k)
    event = controller.step(action="Teleport", x=nx, y=ny, z=nz)
    success = event.metadata.get("lastActionSuccess", False)

    # frame/debug
    _, rgb = get_frame(controller)
    new_xz = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                       controller.last_event.metadata["agent"]["position"]["z"]], dtype=float)
    new_raw_dist = float(np.linalg.norm(new_xz - raw_target_coords))
    dist_to_next = float(np.linalg.norm(new_xz - np.array([nx, nz], dtype=float)))

    if SAVE_DEBUG_EVERY > 0 and (step % SAVE_DEBUG_EVERY == 0):
        cv2.imwrite(f"debug_astar_fixed_{step}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    print(f"Step {step}: TELEPORT ok={success} rawDist={new_raw_dist:.2f} "
          f"toNext={dist_to_next:.3f} pos={new_xz} path_i={path_i}/{len(path)-1}")

    if not success:
        # If teleport fails (rare), block that edge and replan
        e = frozenset((cur_k, next_k))
        blocked_edges.add(e)
        print(f"Teleport failed. Blocking edge {cur_k}<->{next_k} and replanning...")

        cur_k2 = nearest_key(new_xz)
        new_path = astar(cur_k2, goal_k, blocked_edges)
        if new_path is None:
            print("Replan failed: no path found. Stopping.")
            time.sleep(WAIT_ON_REACH_SEC)
            break
        path = new_path
        path_i = 0
        print(f"Replanned. New path length = {len(path)}")
    else:
        # Advance
        path_i += 1

    step += 1
    time.sleep(STEP_DELAY)

if step >= max_steps:
    print("Max steps reached, stopping...")

final_pos = np.array([
    controller.last_event.metadata["agent"]["position"]["x"],
    controller.last_event.metadata["agent"]["position"]["z"]
], dtype=float)

final_error_raw = float(np.linalg.norm(final_pos - raw_target_coords))
final_error_snapped = float(np.linalg.norm(final_pos - snapped_target_coords))

print("\n========== FINAL REPORT ==========")
print(f"Final bot position (x,z):      {final_pos}")
print(f"Raw object position (x,z):     {raw_target_coords}")
print(f"Snapped target position (x,z): {snapped_target_coords}")
print(f"Final error RAW (m):           {final_error_raw:.6f}")
print(f"(debug) error SNAPPED (m):     {final_error_snapped:.6f}")
print("==================================\n")

controller.stop()
