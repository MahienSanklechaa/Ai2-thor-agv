from ai2thor.controller import Controller
import cv2
import numpy as np
import random

# Initialize AI2-THOR to load a scene;
controller = Controller(scene="FloorPlan1", width=300, height=300, renderDepthImage=False)

# selecting a random object as target
event = controller.step(action="Pass")
objects = event.metadata["objects"]
if objects:
    target_obj = random.choice(objects)
    target_coords = np.array([target_obj["position"]["x"], target_obj["position"]["z"]])
    print(f"Targeting random object '{target_obj['objectType']}' at: {target_coords}")
else:
    target_coords = np.array([2.0, 2.0])
    print("No objects found, using fallback target:", target_coords)

# Get reachable positions for teleportation
event = controller.step(action="GetReachablePositions")
reachable_positions = event.metadata["actionReturn"]
print(f"Reachable positions: {len(reachable_positions)} points available")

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
    mask = norms > 1.0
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

def check_obstacles(controller, current_pos):
    objects = controller.last_event.metadata["objects"]
    nearby = [obj for obj in objects if np.linalg.norm(np.array([obj["position"]["x"], obj["position"]["z"]]) - current_pos) < 0.5]
    return len(nearby) > 0

def steer_agent(controller, force, last_pos, stuck_count, fail_count, rotation_count, target_coords, reachable_positions, visited_positions, best_distance):
    current_pos = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                            controller.last_event.metadata["agent"]["position"]["z"]])
    rotation = controller.last_event.metadata["agent"]["rotation"]["y"]
    
    target_dir = target_coords - current_pos
    target_angle = np.arctan2(target_dir[0], target_dir[1]) * 180 / np.pi   # AI2-THOR yaw: 0 deg = +z, 90 deg = +x
    has_obstacles = check_obstacles(controller, current_pos)
    distance = np.linalg.norm(current_pos - target_coords)
    
    best_distance = min(best_distance, distance)
    
    # Check for stuck state or repeated failures
    if np.linalg.norm(current_pos - last_pos) < 0.01:
        stuck_count += 1
    else:
        stuck_count = 0
    
    # Teleport if stuck, failing, or no progress
    if stuck_count > 3 or fail_count > 3 or (step > 10 and distance > best_distance + 0.1):
        print("Stuck, failing, or no progress, teleporting closer...")
        nearest = find_nearest_unvisited(target_coords, reachable_positions, visited_positions)
        event = controller.step(action="Teleport", x=nearest["x"], z=nearest["z"], y=nearest["y"])
        new_pos = np.array([event.metadata["agent"]["position"]["x"], event.metadata["agent"]["position"]["z"]])
        new_distance = np.linalg.norm(new_pos - target_coords)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Teleport to {nearest}, Success: {success}, New Pos: {new_pos}, New Distance: {new_distance:.2f}")
        
        if success and new_distance < best_distance:
            visited_positions.append(new_pos)
            return new_pos, 0, 0, 0, new_distance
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
            return new_pos, 0, 0, 0, min(best_distance, new_distance)
    
    # Use direct target angle when close to target
    angle = target_angle if distance < 3.0 else (np.arctan2(force[1], force[0]) * 180 / np.pi if has_obstacles else target_angle)
    angle_diff = (angle - rotation) % 360
    if angle_diff > 180:
        angle_diff -= 360
    
    if abs(angle_diff) > 10 and rotation_count < 3:  
        action = "RotateRight" if angle_diff > 0 else "RotateLeft"
        event = controller.step(action=action, degrees=10)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Rotating {action}, Success: {success}")
        fail_count = 0 if success else fail_count + 1
        rotation_count += 1
    else:
        event = controller.step(action="MoveAhead", moveMagnitude=0.25)
        success = event.metadata.get("lastActionSuccess", False)
        print(f"Moving ahead, Success: {success}")
        fail_count = 0 if success else fail_count + 1
        rotation_count = 0  # Reset rotation count after move attempt
        if not success and fail_count == 1:
            print("Move ahead failed, rotating to avoid obstacle...")
            event = controller.step(action="RotateLeft", degrees=90)
            print(f"RotateLeft success: {event.metadata.get('lastActionSuccess', False)}")
    
    return current_pos, stuck_count, fail_count, rotation_count, best_distance

# Main loop
prev_frame, _ = get_frame(controller)
target_img_coords = np.array([150.0, 150.0])
last_pos = start_pos
max_steps = 500
step = 0
stuck_count = 0
fail_count = 0
rotation_count = 0
visited_positions = [start_pos]
best_distance = np.linalg.norm(start_pos - target_coords)

while step < max_steps:
    curr_frame, rgb_frame = get_frame(controller)
    old_points, new_points = compute_optical_flow(prev_frame, curr_frame)
    
    if old_points is None:
        print(f"Step {step}: No features detected, rotating...")
        event = controller.step(action="RotateRight", degrees=10)
        prev_frame = curr_frame.copy()
        step += 1
        continue
    
    foe = estimate_foe(old_points, new_points)
    has_obstacles = check_obstacles(controller, last_pos)
    force = compute_potential_field(old_points, new_points, foe, target_img_coords, has_obstacles)
    last_pos, stuck_count, fail_count, rotation_count, best_distance = steer_agent(
        controller, force, last_pos, stuck_count, fail_count, rotation_count, target_coords, reachable_positions, visited_positions, best_distance
    )
    
    current_pos = np.array([controller.last_event.metadata["agent"]["position"]["x"],
                            controller.last_event.metadata["agent"]["position"]["z"]])
    distance = np.linalg.norm(current_pos - target_coords)
    rotation = controller.last_event.metadata["agent"]["rotation"]["y"]
    print(f"Step {step}: Distance: {distance:.2f}, Features: {len(old_points)}, FOE: {foe}, Pos: {current_pos}, Rotation: {rotation}")
    
    # debugging
    debug_frame = rgb_frame.copy()
    cv2.circle(debug_frame, (int(foe[0]), int(foe[1])), 5, (0, 255, 0), -1)
    cv2.circle(debug_frame, (int(target_img_coords[0]), int(target_img_coords[1])), 5, (255, 0, 0), -1)
    cv2.imwrite(f"debug_frame_{step}.png", debug_frame)
    
    if distance < 0.5:
        print(f"Target ({target_obj['objectType']}) reached!")
        break
    
    prev_frame = curr_frame.copy()
    step += 1

if step >= max_steps:
    print("Max steps reached, stopping...")
controller.stop()