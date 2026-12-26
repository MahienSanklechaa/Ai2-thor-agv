import cv2
import numpy as np
from collections import deque

#basically kernel is a matrix which gives an approx of gradient of the image. 
#The gradient helps in checking the intensity change along x (here) which in turn helps in corner detecion.
#we apply the kernel on the matrix.
def gradientX(image):
    kernelX = np.array([[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]], dtype=np.float64)
    return cv2.filter2D(image, cv2.CV_64F, kernelX) / 8

def gradientY(image):
    kernelY = np.array([[-1, -2, -1],[ 0,  0,  0],[ 1,  2,  1]], dtype=np.float64)
    return cv2.filter2D(image, cv2.CV_64F, kernelY) / 8

# Parameters
window_size = 15
w=window_size // 2
max=300
quality_level=0.01
min_distance = 15
trail_length = 40
motion_threshold = 5
min_motion_area = 500

cap = cv2.VideoCapture('subTask-1/OPF.mp4')

# Read first frame
ret, prev_frame = cap.read()
prev_frame_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_frame_gray = cv2.GaussianBlur(prev_frame_gray, (5, 5), 0)
height, width = prev_frame_gray.shape
points = np.empty((0, 2), dtype=np.float32)
trajectory = []

def detect_corners(gray, mask=None):
    # print(cv2.goodFeaturesToTrack(gray, maxCorners=max,qualityLevel=quality_level,minDistance=min_distance,mask=mask))
    return cv2.goodFeaturesToTrack(gray, maxCorners=max,qualityLevel=quality_level,minDistance=min_distance,mask=mask)

def initialize_points(gray):
    corners = detect_corners(gray)
    if corners is not None:
        new_points = corners.squeeze(axis=1).astype(np.float32)
        new_trajectory = [deque([(x, y)], maxlen=trail_length) for x, y in new_points]
        return new_points, new_trajectory
    return np.empty((0, 2), dtype=np.float32), []

points, trajectory = initialize_points(prev_frame_gray)

while True:
    ret, curr_frame = cap.read()
    if not ret:
        break

    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.GaussianBlur(curr_gray, (5, 5), 0).astype(np.float64)

    # Compute gradients
    Ix = gradientX(prev_frame_gray)
    Iy = gradientY(prev_frame_gray)
    It = curr_gray - prev_frame_gray

    # Detect motion regions using temporal gradient, 255-motion detected,0-not
    motion = cv2.threshold(np.abs(It), motion_threshold, 255, cv2.THRESH_BINARY)[1]
    motion = motion.astype(np.uint8)
    motion = cv2.dilate(motion, np.ones((5, 5), np.uint8))

    # Find contours/boundary/corner of motion regions
    contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    motion_regoin = np.zeros_like(motion)
    for con in contours:
        if cv2.contourArea(con) > min_motion_area:
            # bw, bh: do not reuse w here, it is the Lucas-Kanade half window
            x, y, bw, bh = cv2.boundingRect(con)
            cv2.rectangle(motion_regoin, (x, y), (x+bw, y+bh), 255, -1)

    new_points = []
    valid_indices = []
    for i, (x_prev, y_prev) in enumerate(points):
        x_prev, y_prev = int(round(x_prev)), int(round(y_prev))
        
        if (x_prev - w < 0 or x_prev + w >= width or
            y_prev - w < 0 or y_prev + w >= height):
            continue

        # Calculate optical flow
        Ix_window = Ix[y_prev-w:y_prev+w+1, x_prev-w:x_prev+w+1].flatten()
        Iy_window = Iy[y_prev-w:y_prev+w+1, x_prev-w:x_prev+w+1].flatten()
        It_window = It[y_prev-w:y_prev+w+1, x_prev-w:x_prev+w+1].flatten()

        A = np.vstack((Ix_window, Iy_window)).T
        b = -It_window

        try:
            ATA = A.T @ A
            if np.linalg.det(ATA) < 1e-5:
                raise np.linalg.LinAlgError
            uv = np.linalg.inv(ATA) @ (A.T @ b)
            u, v = uv
        except np.linalg.LinAlgError:
            u, v = 0, 0

        new_x = x_prev + u
        new_y = y_prev + v

        # Validate new position
        if 0 <= new_x < width and 0 <= new_y < height:
            new_points.append([new_x, new_y])
            valid_indices.append(i)

    # Update trajectories with valid points
    new_points = np.array(new_points, dtype=np.float32)
    trajectory = [trajectory[i] for i in valid_indices]
    for i, (x, y) in enumerate(new_points):
        trajectory[i].append((x, y))

    # Detect new corners in motion regions
    if np.count_nonzero(motion_regoin) > 0:
        new_corners = detect_corners(curr_gray.astype(np.uint8), motion_regoin)
        if new_corners is not None:
            new_corners = new_corners.squeeze(axis=1)
            for corner in new_corners:
                x, y = corner.astype(np.float32)
                
                if len(new_points) == 0:
                    new_points = np.array([[x, y]], dtype=np.float32)
                    hist = deque(maxlen=trail_length)
                    hist.append((x, y))
                    trajectory.append(hist)
                    continue
                #so that 2 points choosen to show arent too close to one other
                distances = np.linalg.norm(new_points - [x, y], axis=1)
                if np.min(distances) > min_distance:
                    new_points = np.vstack([new_points, [x, y]])
                    hist = deque(maxlen=trail_length)
                    hist.append((x, y))
                    trajectory.append(hist)

    # Limit total number of points
    if len(new_points) > max:
        keep_indices = np.random.choice(len(new_points), max, replace=False)
        new_points = new_points[keep_indices]
        trajectory = [trajectory[i] for i in keep_indices]

    #drawinf the horiz white lines to show the trjec of the given point
    vis = curr_frame.copy()
    for history in trajectory:
        if len(history) >= 2:
            pts = np.array(history, dtype=np.int32)
            for j in range(1, len(pts)):
                alpha = j/len(history) 
                cv2.line(vis, tuple(pts[j-1]), tuple(pts[j]), 
                        (255, 255, 255), 1, lineType=cv2.LINE_AA)
    
    for x, y in new_points:
        cv2.circle(vis, (int(round(x)), int(round(y))), 
                3, (0, 255, 0), -1)

    cv2.imshow('Object Tracking', vis)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

    prev_frame_gray = curr_gray.copy()
    points = new_points.copy()

cap.release()
cv2.destroyAllWindows()