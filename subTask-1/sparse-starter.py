import cv2 as cv
import numpy as np

cap=cv.VideoCapture("subTask-1/OPF.mp4")
ret, first_frame = cap.read()
#params for Shi-tomsi corner detection
feature_params=dict(maxCorners=250, qualityLevel=0.1,minDistance=5,blockSize=7)
#params for Lucas-Kandade optical flow 
lk_params = dict(winSize = (15,15), maxLevel = 2, criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
#gray-scaling it so as to convert rgb to a single guy since we only need brightness of pixels and not the color
prev_frame_gray=cv.cvtColor(first_frame,cv.COLOR_BGR2GRAY)
prev = cv.goodFeaturesToTrack(prev_frame_gray, mask = None, **feature_params)
color = np.random.randint(0, 255, (prev.shape[0], 3))
mask = np.zeros_like(first_frame)
frame_count = 0

while(cap.isOpened()):
    ret,frame=cap.read()
    #gray scaling each frame as it comes:
    gray_eachNew_frame=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    prev = cv.goodFeaturesToTrack(prev_frame_gray, mask = None, **feature_params)
    next, status, error = cv.calcOpticalFlowPyrLK(prev_frame_gray, gray_eachNew_frame, prev, None, **lk_params)
    good_old = prev[status == 1].astype(int)
    good_new = next[status == 1].astype(int)

    for i, (new, old) in enumerate(zip(good_new, good_old)):
        # Returns a contiguous flattened array as (x, y) coordinates for new point
        a, b = new.ravel()
        # Returns a contiguous flattened array as (x, y) coordinates for old point
        c, d = old.ravel()
        # Draws line between new and old position with green color and 2 thickness
        mask = cv.line(mask, (a, b), (c, d), color[i].tolist(), 2)
        # Draws filled circle (thickness of -1) at new position with green color and radius of 3
        frame = cv.circle(frame, (a, b), 4, color[i].tolist(), -1)
    # Overlays the optical flow tracks on the original frame
    output = cv.add(frame, mask)
    prev_frame_gray=gray_eachNew_frame.copy()
    prev = good_new.reshape(-1, 1, 2)
    cv.imshow("sparse optical flow", output)

    if cv.waitKey(18) & 0xFF == ord('q'):
        break
    frame_count += 1
    if frame_count % 55 == 0:
        mask = np.zeros_like(first_frame)
        p0 = cv.goodFeaturesToTrack(prev_frame_gray, mask=None, **feature_params)

    
cap.release()
cv.destroyAllWindows()