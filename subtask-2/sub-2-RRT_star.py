from ai2thor.controller import Controller
import numpy as np
import random
import time
import math

# ----------------------------
# USER TUNABLES
# ----------------------------
SCENE = "FloorPlan1"
W, H = 300, 300

# Slow down so you can see it
STEP_DELAY = 0.20

# Execution controls
MOVE_MAG_FAR = 0.25
MOVE_MAG_NEAR = 0.10
ROT_DEG_FAR = 10
ROT_DEG_NEAR = 5
ANGLE_EPS_FAR = 10
ANGLE_EPS_NEAR = 3
NEAR_DIST = 1.2

# Stop criteria
REACH_THRESH_SNAPPED = 0.25   # to snapped goal
REACH_THRESH_RAW = 0.60       # to raw object center (often on counter etc.)

# RRT* parameters
RRT_MAX_ITERS = 6000
GOAL_BIAS = 0.12              # probability of sampling the goal
STEP_SIZE = 0.75              # meters (tree expansion step)
RADIUS_MIN = 1.25             # meters (rewire/search radius lower bound)
SMOOTH_TRIES = 150

# Safety
MAX_ACTION_STEPS = 1200
NO_PROGRESS_LIMIT = 4         # consecutive "pose didn't change" counts

# ----------------------------
# Helpers
# ----------------------------
def norm2(a, b):
    return float(np.linalg.norm(a - b))

def angle_to_target_deg(curr_xz, target_xz):
    """
    AI2-THOR convention: yaw=0 faces +z, yaw=90 faces +x.
    So desired yaw = atan2(dx, dz) in degrees.
    """
    dx = target_xz[0] - curr_xz[0]
    dz = target_xz[1] - curr_xz[1]
    ang = math.degrees(math.atan2(dx, dz)) % 360.0
    return ang

def shortest_angle_diff_deg(desired, current):
    d = (desired - current + 180.0) % 360.0 - 180.0
    return d

def interpolate(a, b, step):
    d = norm2(a, b)
    if d < 1e-9:
        return [a.copy()]
    k = max(2, int(math.ceil(d / step)) + 1)
    return [a + (b - a) * (i / (k - 1)) for i in range(k)]

def build_reachable_arrays(reachable_positions):
    R = np.array([[p["x"], p["z"]] for p in reachable_positions], dtype=float)
    Y = np.array([p["y"] for p in reachable_positions], dtype=float)
    return R, Y

def infer_grid_size(R):
    # estimate smallest non-zero pairwise distance (rough)
    if len(R) < 2:
        return 0.25
    # sample a few points to keep it fast
    idx = np.random.choice(len(R), size=min(30, len(R)), replace=False)
    dmin = 1e9
    for i in idx:
        di = np.linalg.norm(R - R[i], axis=1)
        di = di[di > 1e-6]
        if len(di):
            dmin = min(dmin, float(np.min(di)))
    # fallback
    if not np.isfinite(dmin) or dmin > 10:
        return 0.25
    # round to nice value
    return round(dmin / 0.05) * 0.05

class ReachableIndex:
    def __init__(self, R, Y):
        self.R = R
        self.Y = Y

    def nearest_idx(self, xz):
        d = np.linalg.norm(self.R - xz, axis=1)
        return int(np.argmin(d))

    def snap(self, xz):
        i = self.nearest_idx(xz)
        return self.R[i].copy(), i

    def y_of_idx(self, i):
        return float(self.Y[i])

def edge_is_free(a, b, reach: ReachableIndex, grid, tol, blocked_idx_set):
    """
    Approx collision check: along straight segment, every ~grid/2 point must be close to reachable.
    Also disallow endpoints that are explicitly blocked.
    """
    _, ia = reach.snap(a)
    _, ib = reach.snap(b)
    if ia in blocked_idx_set or ib in blocked_idx_set:
        return False

    pts = interpolate(a, b, step=max(grid * 0.5, 0.05))
    for q in pts:
        s, iq = reach.snap(q)
        if iq in blocked_idx_set:
            return False
        if np.linalg.norm(q - s) > tol:
            return False
    return True

# ----------------------------
# RRT* Planner (on reachable set)
# ----------------------------
def rrt_star_plan(reach: ReachableIndex, start_xz, goal_xz, grid,
                  max_iters=6000, goal_bias=0.10, step_size=0.75,
                  radius_min=1.25, blocked_idx_set=None):
    if blocked_idx_set is None:
        blocked_idx_set = set()

    start_s, start_i = reach.snap(start_xz)
    goal_s, goal_i = reach.snap(goal_xz)

    tol = grid * 0.51  # tolerance for "reachable along segment"

    # Tree storage
    nodes = [start_s]
    node_idx = [start_i]  # snapped reachable index for each node
    parent = [-1]
    cost = [0.0]

    def nearest_node(x):
        A = np.array(nodes, dtype=float)
        j = int(np.argmin(np.linalg.norm(A - x, axis=1)))
        return j

    def near_nodes(x, radius):
        A = np.array(nodes, dtype=float)
        d = np.linalg.norm(A - x, axis=1)
        return np.where(d <= radius)[0].tolist()

    def steer(x_from, x_to):
        v = x_to - x_from
        d = float(np.linalg.norm(v))
        if d < 1e-9:
            return x_from.copy()
        if d <= step_size:
            x_new = x_to.copy()
        else:
            x_new = x_from + v * (step_size / d)
        x_new, _ = reach.snap(x_new)
        return x_new

    # Main loop
    best_goal_node = None
    best_goal_cost = float("inf")

    for it in range(max_iters):
        # Sample
        if random.random() < goal_bias:
            x_rand = goal_s
        else:
            # sample from reachable positions directly
            ridx = random.randrange(len(reach.R))
            if ridx in blocked_idx_set:
                continue
            x_rand = reach.R[ridx]

        j_near = nearest_node(x_rand)
        x_near = nodes[j_near]
        x_new = steer(x_near, x_rand)
        x_new, new_i = reach.snap(x_new)

        if new_i in blocked_idx_set:
            continue

        if any(np.allclose(x_new, n, atol=1e-6) for n in nodes):
            continue

        if not edge_is_free(x_near, x_new, reach, grid, tol, blocked_idx_set):
            continue

        # Rewire radius (simple practical choice)
        n = len(nodes) + 1
        radius = max(radius_min, 2.0 * math.sqrt(math.log(n) / n))

        candidates = near_nodes(x_new, radius)

        # Choose best parent
        best_p = j_near
        best_c = cost[j_near] + norm2(x_near, x_new)

        for j in candidates:
            xj = nodes[j]
            c = cost[j] + norm2(xj, x_new)
            if c < best_c:
                if edge_is_free(xj, x_new, reach, grid, tol, blocked_idx_set):
                    best_c = c
                    best_p = j

        nodes.append(x_new)
        node_idx.append(new_i)
        parent.append(best_p)
        cost.append(best_c)
        new_node_id = len(nodes) - 1

        # Rewire neighbors through x_new
        for j in candidates:
            xj = nodes[j]
            new_cost = cost[new_node_id] + norm2(x_new, xj)
            if new_cost + 1e-9 < cost[j]:
                if edge_is_free(x_new, xj, reach, grid, tol, blocked_idx_set):
                    parent[j] = new_node_id
                    cost[j] = new_cost

        # Check connection to goal
        dg = norm2(x_new, goal_s)
        if dg <= grid * 0.51:
            if cost[new_node_id] < best_goal_cost:
                best_goal_cost = cost[new_node_id]
                best_goal_node = new_node_id

    # If goal not reached exactly, connect nearest-to-goal if possible
    if best_goal_node is None:
        A = np.array(nodes, dtype=float)
        j = int(np.argmin(np.linalg.norm(A - goal_s, axis=1)))
        if edge_is_free(nodes[j], goal_s, reach, grid, tol, blocked_idx_set):
            nodes.append(goal_s)
            node_idx.append(goal_i)
            parent.append(j)
            cost.append(cost[j] + norm2(nodes[j], goal_s))
            best_goal_node = len(nodes) - 1

    if best_goal_node is None:
        return None, start_s, goal_s

    # Reconstruct path
    path = []
    cur = best_goal_node
    while cur != -1:
        path.append(nodes[cur])
        cur = parent[cur]
    path.reverse()

    return path, start_s, goal_s

def smooth_path(path, reach: ReachableIndex, grid, blocked_idx_set, tries=150):
    if path is None or len(path) <= 2:
        return path
    tol = grid * 0.51
    for _ in range(tries):
        if len(path) <= 2:
            break
        i = random.randrange(0, len(path) - 1)
        j = random.randrange(i + 1, len(path))
        if j == i + 1:
            continue
        if edge_is_free(path[i], path[j], reach, grid, tol, blocked_idx_set):
            path = path[:i+1] + path[j:]
    return path

# ----------------------------
# Execution (follow waypoints)
# ----------------------------
def get_agent_xz_rot(controller):
    a = controller.last_event.metadata["agent"]
    x = float(a["position"]["x"])
    z = float(a["position"]["z"])
    rot = float(a["rotation"]["y"])
    return np.array([x, z], dtype=float), rot

def follow_waypoints(controller, path, goal_raw_xz, goal_snapped_xz, reach: ReachableIndex, grid,
                    blocked_idx_set, step_delay=0.2):
    if path is None or len(path) == 0:
        return False, "No path"

    no_prog = 0
    action_steps = 0

    # Walk through waypoints (skip path[0] since it's the current location)
    wp_i = 1
    while action_steps < MAX_ACTION_STEPS:
        pos, rot = get_agent_xz_rot(controller)

        # Success check
        d_sn = norm2(pos, goal_snapped_xz)
        d_raw = norm2(pos, goal_raw_xz)
        if d_sn <= REACH_THRESH_SNAPPED or d_raw <= REACH_THRESH_RAW:
            return True, "Reached goal"

        if wp_i >= len(path):
            # no more waypoints, but not reached: fail and let replanner handle
            return False, "End of path but not reached"

        wp = path[wp_i]
        d_wp = norm2(pos, wp)

        # If close to waypoint, advance
        if d_wp <= max(grid * 0.6, 0.20):
            wp_i += 1
            continue

        # Adaptive control near target
        near = (norm2(pos, goal_snapped_xz) < NEAR_DIST)
        move_mag = MOVE_MAG_NEAR if near else MOVE_MAG_FAR
        rot_deg = ROT_DEG_NEAR if near else ROT_DEG_FAR
        ang_eps = ANGLE_EPS_NEAR if near else ANGLE_EPS_FAR

        desired = angle_to_target_deg(pos, wp)
        diff = shortest_angle_diff_deg(desired, rot)

        prev_pos = pos.copy()

        if abs(diff) > ang_eps:
            # rotate toward waypoint
            deg = min(rot_deg, abs(diff))
            action = "RotateRight" if diff > 0 else "RotateLeft"
            ev = controller.step(action=action, degrees=deg)
        else:
            # move forward
            ev = controller.step(action="MoveAhead", moveMagnitude=move_mag)

        ok = bool(ev.metadata.get("lastActionSuccess", False))
        pos2, _ = get_agent_xz_rot(controller)
        moved = norm2(prev_pos, pos2)

        # Detect "soft failure": ok=True but didn't move
        if (not ok) or (moved < 0.01 and ev.metadata.get("lastActionSuccess", True)):
            no_prog += 1
        else:
            no_prog = 0

        # If no progress repeatedly -> mark front cell blocked & trigger replanning
        if no_prog >= NO_PROGRESS_LIMIT:
            # approximate "front" point in current heading
            yaw = math.radians(rot)
            front = np.array([pos[0] + math.sin(yaw) * grid, pos[1] + math.cos(yaw) * grid], dtype=float)
            _, fidx = reach.snap(front)
            blocked_idx_set.add(fidx)
            return False, f"Stuck/no-progress: blocked idx {fidx}"

        action_steps += 1
        time.sleep(step_delay)

    return False, "Max action steps hit"

# ----------------------------
# MAIN
# ----------------------------
def main():
    controller = Controller(scene=SCENE, width=W, height=H, renderDepthImage=False)

    # selecting a random object as target
    event = controller.step(action="Pass")
    objects = event.metadata["objects"]

    # Get reachable positions for planning
    event = controller.step(action="GetReachablePositions")
    reachable_positions = event.metadata["actionReturn"]
    print(f"Reachable positions: {len(reachable_positions)} points available")

    R, Y = build_reachable_arrays(reachable_positions)
    reach = ReachableIndex(R, Y)
    grid = infer_grid_size(R)
    print(f"Inferred gridSize: {grid}")

    # Filter target objects to reduce unreachable/weird targets
    filtered_objects = [o for o in objects if ("position" in o and o["position"]["y"] < 1.2)]
    if objects:
        target_obj = random.choice(filtered_objects) if filtered_objects else random.choice(objects)
        raw_target = np.array([target_obj["position"]["x"], target_obj["position"]["z"]], dtype=float)
        print(f"Targeting random object* '{target_obj['objectType']}' at RAW: {raw_target}")
    else:
        target_obj = None
        raw_target = np.array([2.0, 2.0], dtype=float)
        print("No objects found, using fallback target:", raw_target)

    # Snap start and goal to reachable
    # Teleport to a reachable start near (0, 1.5)
    start_guess = np.array([0.0, 1.5], dtype=float)
    start_sn, start_i = reach.snap(start_guess)
    start_y = reach.y_of_idx(start_i)
    controller.step(action="Teleport", x=float(start_sn[0]), y=float(start_y), z=float(start_sn[1]))

    # goal snapped
    goal_sn, goal_i = reach.snap(raw_target)
    print(f"Snapped target to reachable: {goal_sn}")

    start_pos, _ = get_agent_xz_rot(controller)
    print(f"Starting position: {start_pos}, Initial snapped distance: {norm2(start_pos, goal_sn):.2f}")

    blocked = set()
    overall_iters = 0

    # Plan-execute-replan loop
    while overall_iters < 30:
        overall_iters += 1

        cur_pos, _ = get_agent_xz_rot(controller)
        cur_sn, cur_i = reach.snap(cur_pos)

        # If already close enough
        if norm2(cur_pos, goal_sn) <= REACH_THRESH_SNAPPED or norm2(cur_pos, raw_target) <= REACH_THRESH_RAW:
            print("Already at goal region.")
            break

        plan, s_sn, g_sn = rrt_star_plan(
            reach=reach,
            start_xz=cur_sn,
            goal_xz=goal_sn,
            grid=grid,
            max_iters=RRT_MAX_ITERS,
            goal_bias=GOAL_BIAS,
            step_size=STEP_SIZE,
            radius_min=RADIUS_MIN,
            blocked_idx_set=blocked,
        )

        if plan is None:
            print("RRT*: failed to find a plan.")
            break

        plan = smooth_path(plan, reach, grid, blocked, tries=SMOOTH_TRIES)

        # Report plan length
        length = 0.0
        for i in range(1, len(plan)):
            length += norm2(plan[i-1], plan[i])
        print(f"RRT*: path nodes={len(plan)} length~{length:.2f}m (blocked={len(blocked)})")

        ok, reason = follow_waypoints(
            controller=controller,
            path=plan,
            goal_raw_xz=raw_target,
            goal_snapped_xz=goal_sn,
            reach=reach,
            grid=grid,
            blocked_idx_set=blocked,
            step_delay=STEP_DELAY
        )

        print(f"Execution: ok={ok} reason={reason}")

        if ok:
            print("Target reached! Holding 5 seconds...")
            time.sleep(5)
            break

    # Final report
    final_pos, _ = get_agent_xz_rot(controller)
    err_raw = norm2(final_pos, raw_target)
    err_sn = norm2(final_pos, goal_sn)

    print("\n========== FINAL REPORT ==========")
    print(f"Final bot position (x,z):      {final_pos}")
    print(f"Raw object position (x,z):     {raw_target}")
    print(f"Snapped target position (x,z): {goal_sn}")
    print(f"Error to RAW object (m):       {err_raw:.6f}")
    print(f"Error to SNAPPED target (m):   {err_sn:.6f}")
    print(f"Blocked cells count:           {len(blocked)}")
    print("==================================\n")

    controller.stop()

if __name__ == "__main__":
    main()
