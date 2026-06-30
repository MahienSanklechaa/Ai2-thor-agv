from ai2thor.controller import Controller
import cv2
import numpy as np
import random
import time

# --- slow down simulation so you can see it ---
STEP_DELAY = 0.40# seconds (try 0.10 to 0.30)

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
    target_coords = np.array([target_obj["position"]["x"], target_obj["position"]["z"]])
    raw_target_coords = target_coords.copy()
    print(f"Targeting random object. '{target_obj['objectType']}' at: {target_coords}")
else:
    target_obj = None
    target_coords = np.array([2.0, 2.0])
    raw_target_coords = target_coords.copy()
    print("No objects found, using fallback target:", target_coords)

# --- (A) Snap object target to nearest reachable nav position ---
# This prevents "tries forever" when object center isn't on navmesh.
def snap_to_reachable(target_xz, reachable_positions):
    if not reachable_positions:
        return target_xz
    best = min(
        reachable_positions,
        key=lambda p: np.linalg.norm(np.array([p["x"], p["z"]]) - target_xz)
    )
    return np.array([best["x"], best["z"]], dtype=float)

target_coords = snap_to_reachable(target_coords.astype(float), reachable_positions)
print("Snapped target to reachable:", target_coords)

# Moves the agent to (x=0.0, z=1.5, y=0.9).
#Saves the starting position.
#Computes initial distance to the target.
event = controller.step(action="Teleport", x=0.0, z=1.5, y=0.9)
start_pos = np.array([event.metadata["agent"]["position"]["x"], event.metadata["agent"]["position"]["z"]])
print(f"Starting position: {start_pos}, Initial distance: {np.linalg.norm(start_pos - target_coords):.2f}")

# Parameters for optical flow;
feature_params = dict(maxCorners=100, qualityLevel=0.1, minDistance=7, blockSize=7)
lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

#returns grascalw image of frame;
def get_frame(controller):
    event = controller.step(action="Pass")
    return cv2.cvtColor(event.frame, cv2.COLOR_RGB2GRAY), event.frame

#optical flow calc using cv.calcOpticalFlowPyrLK();
def compute_optical_flow(prev_frame, curr_frame):
    p0 = cv2.goodFeaturesToTrack(prev_frame, mask=None, **feature_params)
    if p0 is None or len(p0) < 2:
        return None, None
    p1, status, err = cv2.calcOpticalFlowPyrLK(prev_frame, curr_frame, p0, None, **lk_params)
    if p1 is None or status is None:
        return None, None
    good_old = p0[status == 1]
    good_new = p1[status == 1]
    if len(good_old) < 2:
        return None, None
    return good_old, good_new

#Computes motion vectors between frames.
#Finds the converging point of all vectors i.e. the focus of expansion.
def estimate_foe(old_points, new_points):
    flow_vectors = new_points - old_points
    norms = np.linalg.norm(flow_vectors, axis=1)

    # --- tweak: allow smaller motions (helps near-target fine steps) ---
    mask = norms > 0.4

    if np.sum(mask) < 2:
        return np.array([150.0, 150.0])
    old_points = old_points[mask]
    new_points = new_points[mask]
    
    lines = []
    for p0, p1 in zip(old_points, new_points):
        a = p1[1] - p0[1]
        b = p0[0] - p1[0]
        c = p1[0] * p0[1] - p0[0] * p1[1]
        lines.append([a, b, c])
    A = np.array(lines)[:, :2]
    b = -np.array(lines)[:, 2]
    try:
        foe, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if not (0 <= foe[0] <= 300 and 0 <= foe[1] <= 300):
            return np.array([150.0, 150.0])
        return foe
    except:
        return np.array([150.0, 150.0])

#Repulsive forces push away from obstacles;
#Attractive force pulls toward the target;
#Combines them to steer the agent;
def compute_potential_field(old_points, new_points, foe, target_img_coords, obstacles_nearby):
    flow_vectors = new_points - old_points
    repulsive = np.zeros(2, dtype=float)
    for p0, p1 in zip(old_points, new_points):
        flow = p1 - p0
        to_foe = foe - p0
        angle = np.arctan2(flow[1], flow[0]) - np.arctan2(to_foe[1], to_foe[0])
        if abs(angle) > np.pi / 4:
            repulsive -= flow / (np.linalg.norm(flow) + 1e-6)
    attractive = target_img_coords - foe
    attractive = attractive / (np.linalg.norm(attractive) + 1e-6)
    return 0.5 * repulsive + (0.5 if obstacles_nearby else 1.0) * attractive

def find_nearest_unvisited(target, reachable_positions, visited_positions):
    distances = [np.linalg.norm(np.array([p["x"], p["z"]]) - target) for p in reachable_positions]
    candidates = [(i, d) for i, d in enumerate(distances)]
    # Filter out visited positions
    unvisited = []
    for i, d in candidates:
        pos_array = np.array([reachable_positions[i]["x"], reachable_positions[i]["z"]])
        if not any(np.allclose(pos_array, v, atol=0.25) for v in visited_positions):
            unvisited.append((i, d))
    if not unvisited:
        return random.choice(reachable_positions)  # Fallback
    # Sort by distance and pick the closest
    unvisited.sort(key=lambda x: x[1])
    return reachable_positions[unvisited[0][0]]

def check_obstacles(controller, current_pos, last_move_failed, collision_count):
    # --- (C) Use real collision signal first ---
    if last_move_failed or collision_count > 0:
        return True
    # Fallback: nearby object centers (weak, but keep it as a secondary heuristic)
    objects = controller.last_event.metadata["objects"]
    nearby = [obj for obj in objects if np.linalg.norm(np.array([obj["position"]["x"], obj["position"]["z"]]) - current_pos) < 0.5]
    return len(nearby) > 0

def steer_agent(controller, force, last_pos, stuck_count, fail_count, rotation_count, collision_count,
                target_coords, reachable_positions, visited_positions, best_distance, last_move_failed):
    current_pos = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                            controller.last_event.metadata["agent"]["position"]["z"]])
    rotation = controller.last_event.metadata["agent"]["rotation"]["y"]
    
    target_dir = target_coords - current_pos
    target_angle = np.arctan2(target_dir[1], target_dir[0]) * 180 / np.pi
    has_obstacles = check_obstacles(controller, current_pos, last_move_failed, collision_count)
    distance = np.linalg.norm(current_pos - target_coords)
    
    best_distance = min(best_distance, distance)

    # --- fine control values near the target (better accuracy + looks slower) ---
    near_dist = 1.2
    rotate_deg = 5 if distance < near_dist else 10
    move_mag   = 0.10 if distance < near_dist else 0.25
    angle_eps  = 3 if distance < near_dist else 10
    max_rot_streak = 6 if distance < near_dist else 3
    
    # Check for stuck state or repeated failures
    # (tweak: slightly tighter threshold so fine steps aren't misread as progress)
    if np.linalg.norm(current_pos - last_pos) < 0.005:
        stuck_count += 1
    else:
        stuck_count = 0
    
    # Teleport if stuck, failing, or no progress
    if stuck_count > 3 or fail_count > 3 or collision_count > 3 or (step > 10 and distance > best_distance + 0.1):
        print("Stuck, failing, or no progress, teleporting closer...")
        nearest = find_nearest_unvisited(target_coords, reachable_positions, visited_positions)
        event = controller.step(action="Teleport", x=nearest["x"], z=nearest["z"], y=nearest["y"])
        new_pos = np.array([event.metadata["agent"]["position"]["x"], event.metadata["agent"]["position"]["z"]])
        new_distance = np.linalg.norm(new_pos - target_coords)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Teleport to {nearest}, Success: {success}, New Pos: {new_pos}, New Distance: {new_distance:.2f}")
        
        if success and new_distance < best_distance:
            visited_positions.append(new_pos)
            return new_pos, 0, 0, 0, 0, new_distance, False  # reset counters after good teleport
        else:
            print("Teleport didn’t improve distance! Trying next best position...")
            visited_positions.append(new_pos) 
            next_candidates = sorted(
                [(p, np.linalg.norm(np.array([p["x"], p["z"]]) - target_coords)) for p in reachable_positions 
                if not any(np.allclose(np.array([p["x"], p["z"]]), v, atol=0.25) for v in visited_positions)],
                key=lambda x: x[1]
            )
            if next_candidates:
                next_pos = next_candidates[0][0]
                event = controller.step(action="Teleport", x=next_pos["x"], z=next_pos["z"], y=next_pos["y"])
                new_pos = np.array([event.metadata["agent"]["position"]["x"], event.metadata["agent"]["position"]["z"]])
                new_distance = np.linalg.norm(new_pos - target_coords)
                success = event.metadata.get("lastActionSuccess", False)
                print(f"Next best teleport to {next_pos}, Success: {success}, New Pos: {new_pos}, New Distance: {new_distance:.2f}")
                if success:
                    visited_positions.append(new_pos)
            return new_pos, 0, 0, 0, 0, min(best_distance, new_distance), False
    
    # Use direct target angle when close to target
    angle = target_angle if distance < 3.0 else (np.arctan2(force[1], force[0]) * 180 / np.pi if has_obstacles else target_angle)
    angle_diff = (angle - rotation) % 360
    if angle_diff > 180:
        angle_diff -= 360
    
    last_move_failed = False
    
    if abs(angle_diff) > angle_eps and rotation_count < max_rot_streak:  
        action = "RotateRight" if angle_diff > 0 else "RotateLeft"
        event = controller.step(action=action, degrees=rotate_deg)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Rotating {action}, Success: {success}")
        fail_count = 0 if success else fail_count + 1
        rotation_count += 1
        # rotation shouldn't count as collision
    else:
        event = controller.step(action="MoveAhead", moveMagnitude=move_mag)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Moving ahead, Success: {success}")
        fail_count = 0 if success else fail_count + 1
        rotation_count = 0  # Reset rotation count after move attempt
        
        # --- (C) collision handling using lastActionSuccess ---
        if not success:
            last_move_failed = True
            collision_count += 1
            
            # Escalate: first failure rotate 90, repeated failures rotate 180
            if collision_count == 1:
                print("Move ahead failed, rotating to avoid obstacle...")
                event = controller.step(action="RotateLeft", degrees=90)
                print(f"RotateLeft success: {event.metadata.get('lastActionSuccess', False)}")
            elif collision_count >= 2:
                print("Repeated collision, rotating more aggressively...")
                event = controller.step(action="RotateRight", degrees=180)
                print(f"RotateRight 180 success: {event.metadata.get('lastActionSuccess', False)}")
        else:
            collision_count = 0  # reset on successful move
    
    # --- Bugfix: return the NEW position after action, not the old one ---
    new_pos = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                        controller.last_event.metadata["agent"]["position"]["z"]])
    
    return new_pos, stuck_count, fail_count, rotation_count, collision_count, best_distance, last_move_failed

# Main loop
prev_frame, _ = get_frame(controller)
target_img_coords = np.array([150.0, 150.0])
last_pos = start_pos
max_steps = 500
step = 0
stuck_count = 0
fail_count = 0
rotation_count = 0
collision_count = 0
last_move_failed = False
visited_positions = [start_pos]
best_distance = np.linalg.norm(start_pos - target_coords)

# --- (B) Flow timing fix: compute optical flow across actual motion.
# We will:
# 1) Use the LAST computed force to act (initially straight toward target using [1,0])
# 2) After action, capture new frame
# 3) Compute flow(prev_frame -> curr_frame) and update force for next step
force = np.array([1.0, 0.0], dtype=float)

# --- improved accuracy ---
REACH_THRESHOLD = 0.30  # closer stop (works well with navmesh step sizes)

while step < max_steps:
    # Take action first using last force (this ensures motion between frames)
    last_pos, stuck_count, fail_count, rotation_count, collision_count, best_distance, last_move_failed = steer_agent(
        controller, force, last_pos, stuck_count, fail_count, rotation_count, collision_count,
        target_coords, reachable_positions, visited_positions, best_distance, last_move_failed
    )
    
    # Now get the frame AFTER movement
    curr_frame, rgb_frame = get_frame(controller)
    old_points, new_points = compute_optical_flow(prev_frame, curr_frame)
    
    if old_points is None:
        print(f"Step {step}: No features detected, rotating...")
        event = controller.step(action="RotateRight", degrees=10)
        prev_frame = curr_frame.copy()
        step += 1
        time.sleep(STEP_DELAY)
        continue
    
    foe = estimate_foe(old_points, new_points)
    current_pos = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                            controller.last_event.metadata["agent"]["position"]["z"]])
    distance = np.linalg.norm(current_pos - target_coords)
    rotation = controller.last_event.metadata["agent"]["rotation"]["y"]
    
    # Compute obstacle flag (collision-informed)
    has_obstacles = check_obstacles(controller, current_pos, last_move_failed, collision_count)
    
    # Update force for the NEXT step based on actual motion flow
    force = compute_potential_field(old_points, new_points, foe, target_img_coords, has_obstacles)
    
    print(f"Step {step}: Distance: {distance:.2f}, Features: {len(old_points)}, FOE: {foe}, Pos: {current_pos}, Rotation: {rotation}")
    
    # debugging
    debug_frame = rgb_frame.copy()
    cv2.circle(debug_frame, (int(foe[0]), int(foe[1])), 5, (0, 255, 0), -1)
    cv2.circle(debug_frame, (int(target_img_coords[0]), int(target_img_coords[1])), 5, (255, 0, 0), -1)
    cv2.imwrite(f"debug_frame_{step}.png", debug_frame)
    
    if distance < REACH_THRESHOLD:
        if target_obj is not None:
            print(f"Target ({target_obj['objectType']}) reached!")
        else:
            print("Target reached!")
        time.sleep(5)
        break
    
    prev_frame = curr_frame.copy()
    step += 1

    # --- slow down so you can visually track movement ---
    time.sleep(STEP_DELAY)

if step >= max_steps:
    print("Max steps reached, stopping...")

final_pos = np.array([
    controller.last_event.metadata["agent"]["position"]["x"],
    controller.last_event.metadata["agent"]["position"]["z"]
], dtype=float)

final_error_snapped = float(np.linalg.norm(final_pos - target_coords))
final_error_raw = float(np.linalg.norm(final_pos - raw_target_coords))

diff = final_pos - target_coords

print("\n========== FINAL REPORT ==========")
print(f"Final bot position (x,z):      {final_pos}")
print(f"Raw object position (x,z):     {raw_target_coords}")
print(f"Snapped target position (x,z): {target_coords}")

controller.stop()
