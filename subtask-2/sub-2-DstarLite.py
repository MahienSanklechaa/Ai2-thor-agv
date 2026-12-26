from ai2thor.controller import Controller
import numpy as np
import random
import time
import heapq
from math import atan2, pi

SCENE = "FloorPlan1"
WIDTH, HEIGHT = 600, 600

STEP_DELAY = 0.20  

REACH_THRESHOLD_SNAPPED = 0.30   # distance to snapped reachable goal
REACH_THRESHOLD_RAW = 0.80       # distance to raw object position 

ROTATE_DEG = 10                
MOVE_MAG_FAR = 0.25             
MOVE_MAG_NEAR = 0.10           
NEAR_DIST = 1.0                 
MAX_STUCK_STEPS = 12
MIN_PROGRESS_EPS = 1e-3        

def xz_from_event(event):
    p = event.metadata["agent"]["position"]
    return np.array([float(p["x"]), float(p["z"])], dtype=float)

def yaw_from_event(event):
    return float(event.metadata["agent"]["rotation"]["y"])

def angle_deg_to_target(current_xz, target_xz):
    dx = target_xz[0] - current_xz[0]
    dz = target_xz[1] - current_xz[1]
    return atan2(dx, dz) * 180.0 / pi   # AI2-THOR yaw: 0 deg = +z, 90 deg = +x

def wrap_angle_deg(a):
    a = (a + 180.0) % 360.0 - 180.0
    return a

def snap_to_reachable(target_xz, reachable_positions):
    best = min(
        reachable_positions,
        key=lambda p: np.linalg.norm(np.array([p["x"], p["z"]], dtype=float) - target_xz)
    )
    return np.array([best["x"], best["z"]], dtype=float)

def infer_grid_size(reachable_positions):
    xs = sorted(set(round(float(p["x"]), 4) for p in reachable_positions))
    zs = sorted(set(round(float(p["z"]), 4) for p in reachable_positions))

    def min_nonzero_diffs(vals):
        m = float("inf")
        for i in range(1, len(vals)):
            d = abs(vals[i] - vals[i-1])
            if d > 1e-4:
                m = min(m, d)
        return m

    gx = min_nonzero_diffs(xs)
    gz = min_nonzero_diffs(zs)
    g = min(gx, gz)
    if not np.isfinite(g) or g <= 1e-4:
        return 0.25
    # Round to nice value
    for cand in [0.25, 0.5, 0.2, 0.1]:
        if abs(g - cand) < 1e-2:
            return cand
    return float(g)

class DStarLite:
    
    # D* Lite: incremental repair planner on the grid of reachable cells
    # maintains g and rhs values, priority queue for inconsistent nodes
    # supports dynamic edge cost updates (blocks edges when collisions happen)

    INF = 1e18
    def __init__(self, nodes_xz, neighbors, start_id, goal_id):
        self.nodes = nodes_xz             
        self.nbrs = neighbors            
        self.start = start_id
        self.goal = goal_id

        self.cost_override = {}

        self.g = [self.INF] * len(self.nodes)
        self.rhs = [self.INF] * len(self.nodes)
        self.rhs[self.goal] = 0.0

        self.km = 0.0
        self.last_start = self.start

        self.open = []
        self.open_key = {}  
        self._push(self.goal)

    def h(self, a_id, b_id):
        return float(np.linalg.norm(self.nodes[a_id] - self.nodes[b_id]))

    def c(self, u, v):
        key = (u, v)
        if key in self.cost_override:
            return self.cost_override[key]
        return float(np.linalg.norm(self.nodes[u] - self.nodes[v]))

    def calculate_key(self, u):
        g_rhs = min(self.g[u], self.rhs[u])
        return (g_rhs + self.h(self.start, u) + self.km, g_rhs)

    def _push(self, u):
        key = self.calculate_key(u)
        self.open_key[u] = key
        heapq.heappush(self.open, (key[0], key[1], u))

    def _remove(self, u):
        if u in self.open_key:
            del self.open_key[u]

    def update_vertex(self, u):
        if u != self.goal:
            best = self.INF
            # rhs(u) = min_{s in succ(u)} (c(u,s) + g(s))
            for s in self.nbrs[u]:
                cand = self.c(u, s) + self.g[s]
                if cand < best:
                    best = cand
            self.rhs[u] = best

        if u in self.open_key:
            self._remove(u)
        if self.g[u] != self.rhs[u]:
            self._push(u)

    def compute_shortest_path(self, max_iters=200000):
        it = 0
        while self.open:
            it += 1
            if it > max_iters:
                break

            top_k1, top_k2, u = self.open[0]
            if u not in self.open_key:
                heapq.heappop(self.open)
                continue

            k_new = self.calculate_key(u)
            k_old = self.open_key[u]

            if (top_k1, top_k2) != k_old:
                heapq.heappop(self.open)
                continue

            # Termination condition
            start_key = self.calculate_key(self.start)
            if (top_k1, top_k2) >= start_key and self.rhs[self.start] == self.g[self.start]:
                break

            heapq.heappop(self.open)
            self._remove(u)

            if k_old < k_new:
                self._push(u)
            elif self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for p in self.nbrs[u]:  
                    self.update_vertex(p)
            else:
                g_old = self.g[u]
                self.g[u] = self.INF
                self.update_vertex(u)
                for p in self.nbrs[u]:
                    self.update_vertex(p)

    def set_start(self, new_start_id):
        if new_start_id != self.start:
            self.km += self.h(self.last_start, new_start_id)
            self.last_start = new_start_id
            self.start = new_start_id

    def block_edge(self, u, v):
        self.cost_override[(u, v)] = self.INF
        self.cost_override[(v, u)] = self.INF
        self.update_vertex(u)
        self.update_vertex(v)

    def next_step_from_start(self):        
        # After compute_shortest_path, choose next neighbor that greedily follows lowest (c + g), returns neighbor id or None if no path
        if self.g[self.start] >= self.INF / 2:
            return None
        best_s = None
        best_val = self.INF
        for s in self.nbrs[self.start]:
            val = self.c(self.start, s) + self.g[s]
            if val < best_val:
                best_val = val
                best_s = s
        return best_s

    def extract_path_ids(self, max_len=1000):
        path = [self.start]
        cur = self.start
        for _ in range(max_len):
            self.compute_shortest_path()
            nxt = self.next_step_from_start()
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
            self.set_start(cur)
            if cur == self.goal:
                break
        return path


def build_reachable_graph(reachable_positions, gridSize):
    nodes = []
    for p in reachable_positions:
        nodes.append(np.array([float(p["x"]), float(p["z"])], dtype=float))

    def quant(xz):
        ix = int(round(xz[0] / gridSize))
        iz = int(round(xz[1] / gridSize))
        return (ix, iz)

    qmap = {}
    for i, xz in enumerate(nodes):
        qmap[quant(xz)] = i

    neighbors = [[] for _ in range(len(nodes))]

    deltas = [(1,0), (-1,0), (0,1), (0,-1)]
    for i, xz in enumerate(nodes):
        ix, iz = quant(xz)
        for dx, dz in deltas:
            q = (ix + dx, iz + dz)
            if q in qmap:
                j = qmap[q]
                neighbors[i].append(j)

    return nodes, neighbors

def nearest_node_id(nodes_xz, xz):
    #Nearest node id in list
    d2 = [np.linalg.norm(n - xz) for n in nodes_xz]
    return int(np.argmin(d2))

def run():
    # Initialize AI2-THOR
    controller = Controller(scene=SCENE, width=WIDTH, height=HEIGHT, renderDepthImage=False)

    # selecting a random object as target
    event = controller.step(action="Pass")
    objects = event.metadata["objects"]

    # Get reachable positions for navigation graph
    event = controller.step(action="GetReachablePositions")
    reachable_positions = event.metadata["actionReturn"]
    print(f"Reachable positions: {len(reachable_positions)} points available")

    gridSize = infer_grid_size(reachable_positions)
    print(f"Inferred gridSize: {gridSize}")

    filtered_objects = [o for o in objects if ("position" in o and float(o["position"]["y"]) < 1.2)]
    if objects:
        target_obj = random.choice(filtered_objects) if filtered_objects else random.choice(objects)
        raw_target_coords = np.array([float(target_obj["position"]["x"]), float(target_obj["position"]["z"])], dtype=float)
        print(f"Targeting random object '{target_obj['objectType']}' at RAW: {raw_target_coords}")
    else:
        target_obj = None
        raw_target_coords = np.array([2.0, 2.0], dtype=float)
        print("No objects found, using fallback RAW target:", raw_target_coords)

    snapped_goal = snap_to_reachable(raw_target_coords, reachable_positions)
    print(f"Snapped target to reachable: {snapped_goal}")

    event = controller.step(action="Teleport", x=0.0, z=1.5, y=0.9)
    start_xz = xz_from_event(event)
    print(f"Starting position: {start_xz}, Initial snapped distance: {np.linalg.norm(start_xz - snapped_goal):.2f}")

    # Build graph
    nodes_xz, neighbors = build_reachable_graph(reachable_positions, gridSize)

    start_id = nearest_node_id(nodes_xz, start_xz)
    goal_id = nearest_node_id(nodes_xz, snapped_goal)

    # Initialize D* Lite planner
    planner = DStarLite(nodes_xz, neighbors, start_id, goal_id)

    planner.compute_shortest_path()

    step = 0
    stuck_steps = 0
    last_xz = start_xz.copy()

    print("\n Running D* Lite navigation")
    print("Controls used: RotateLeft/RotateRight + MoveAhead\n")

    while step < 2000:
        cur_event = controller.last_event
        cur_xz = xz_from_event(cur_event)
        cur_id = nearest_node_id(nodes_xz, cur_xz)
        planner.set_start(cur_id)

        planner.compute_shortest_path()

        snapped_dist = float(np.linalg.norm(cur_xz - nodes_xz[goal_id]))
        raw_dist = float(np.linalg.norm(cur_xz - raw_target_coords))

        if snapped_dist < REACH_THRESHOLD_SNAPPED or raw_dist < REACH_THRESHOLD_RAW:
            if target_obj is not None:
                print(f"\nTarget ({target_obj['objectType']}) reached!")
            else:
                print("\nTarget reached!")
            time.sleep(5)
            break

        # Choose next node on current best policy
        nxt_id = planner.next_step_from_start()
        if nxt_id is None:
            print("\nNo path available (planner g[start] is INF). Stopping.")
            break

        nxt_xz = nodes_xz[nxt_id]
        to_next = float(np.linalg.norm(nxt_xz - cur_xz))

        cur_yaw = yaw_from_event(cur_event)
        desired_yaw = angle_deg_to_target(cur_xz, nxt_xz)
        yaw_err = wrap_angle_deg(desired_yaw - cur_yaw)

        move_mag = MOVE_MAG_NEAR if snapped_dist < NEAR_DIST else MOVE_MAG_FAR

        if abs(yaw_err) > ROTATE_DEG:
            if yaw_err > 0:
                event = controller.step(action="RotateRight", degrees=ROTATE_DEG)
                action = f"RotateRight({ROTATE_DEG})"
            else:
                event = controller.step(action="RotateLeft", degrees=ROTATE_DEG)
                action = f"RotateLeft({ROTATE_DEG})"
            ok = bool(event.metadata.get("lastActionSuccess", False))
        else:
            event = controller.step(action="MoveAhead", moveMagnitude=move_mag)
            action = f"MoveAhead({move_mag})"
            ok = bool(event.metadata.get("lastActionSuccess", False))

        new_xz = xz_from_event(event)
        progress = float(np.linalg.norm(new_xz - cur_xz))

        print(
            f"Step {step:03d}: action={action:>14} ok={ok} "
            f"snappedDist={snapped_dist:.2f} rawDist={raw_dist:.2f} "
            f"toNext={to_next:.2f} prog={progress:.4f} pos={new_xz} yaw={yaw_from_event(event):.1f}"
        )

        time.sleep(STEP_DELAY)

        # Detect stuck / collision and update planner dynamically (D* Lite repair trigger)
        if (not ok) or (progress < MIN_PROGRESS_EPS and "MoveAhead" in action):
            stuck_steps += 1
            if "MoveAhead" in action:
                u = cur_id
                v = nxt_id
                planner.block_edge(u, v)
                print(f"  -> blocked edge {u} <-> {v} (dynamic update), repairing...")

            if stuck_steps >= MAX_STUCK_STEPS:
                print("  -> too many stuck steps, forcing repairs and trying alternate edges.")
                stuck_steps = 0
        else:
            stuck_steps = 0

        last_xz = new_xz.copy()
        step += 1

    final_event = controller.last_event
    final_xz = xz_from_event(final_event)
    snapped_goal_xz = nodes_xz[goal_id]
    final_error_raw = float(np.linalg.norm(final_xz - raw_target_coords))
    final_error_snapped = float(np.linalg.norm(final_xz - snapped_goal_xz))

    diff = final_xz - snapped_goal_xz

    print("\n----------------FINAL REPORT----------------")
    print(f"Final bot position (x,z):      {final_xz}")
    print(f"Raw object position (x,z):     {raw_target_coords}")
    print(f"Snapped goal node (x,z):       {snapped_goal_xz}")
    print(f"Error to RAW object (m):       {final_error_raw:.6f}")
    print(f"Error to SNAPPED goal (m):     {final_error_snapped:.12f}")
    print(f"Diff (final - snapped):        {diff}")
    print(f"Max abs diff:                  {np.max(np.abs(diff)):.12f}")
    print("---------------------------------------------\n")

    controller.stop()


if __name__ == "__main__":
    run()
