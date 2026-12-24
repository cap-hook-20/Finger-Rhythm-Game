import cv2
import mediapipe as mp
import math
import statistics

Alpha = 0.35
Sample_Count = 60

Finger_Names = ['Index', 'Middle', 'Ring', 'Pinky']
Finger_Tips = [8, 12, 16, 20]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

smoothed_points = None
selected_finger = 0

open_samples = [[] for _ in range(4)]
touch_samples = [[] for _ in range(4)]

recording_mode = None
sample_count = 0

thresholds = [None] * 4


while True:
    
    success, frame = cap.read()
    
    if not success:
        print("Failed to capture webcam frame.")
        break
    
    frame = cv2.flip(frame, 1)
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    display_frame = frame.copy()
    display_frame[:] = 0
    
    distances = None
    
    if results.multi_hand_landmarks:
        
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(
            display_frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )
        
        raw_points = hand.landmark
        
        if smoothed_points is None:
            
            smoothed_points = [
                [p.x, p.y, p.z]
                for p in raw_points
            ]
        else:
        
            for i, p in enumerate(raw_points):
                
                smoothed_points[i][0] = (
                    Alpha * p.x
                    + (1 - Alpha) * smoothed_points[i][0]       
                )
                smoothed_points[i][1] = (
                    Alpha * p.y
                    + (1 - Alpha) * smoothed_points[i][1]       
                )
                smoothed_points[i][2] = (
                    Alpha * p.z
                    + (1 - Alpha) * smoothed_points[i][2]       
                )
                
        points = smoothed_points
        
        palm_width = math.dist(points[5], points[17])
        
        if palm_width > 0.001:
            
            thumb = points[4]
            
            distances = []
            
            for tip_index in Finger_Tips:
                
                finger = points[tip_index]
                
                distance = math.dist(thumb, finger)
                
                distances.append(distance/palm_width)
                
    else:
            
        smoothed_points = None
            
    if distances is not None and recording_mode is not None:
        
        if recording_mode == 'open':
            
            open_samples[selected_finger].append(
                distances[selected_finger]
            )
        elif recording_mode == 'touch':
            
            touch_samples[selected_finger].append(
                distances[selected_finger]
            )
        sample_count += 1
        
        if sample_count >= Sample_Count:
            
            print(
                f"{Finger_Names[selected_finger]}"
                f"{recording_mode} recording complete."
            )   
            
            recording_mode = None
            sample_count = 0
    cv2.putText(
        display_frame,
        "1-4: Select Finger | O: Open | T: Touch | C: Calculate",
        (10, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )
    
    cv2.imshow("Finger Calibrator", display_frame)
    key = cv2.waitKey(1) & 0xFF
    
    if key == 27 or cv2.getWindowProperty(
        "Finger Calibrator", cv2.WND_PROP_VISIBLE
    ) < 1:
        break
    
    
    if key in [
        ord('1'), ord('2'), ord('3'), ord('4')
    ]:
        selected_finger = int(chr(key)) - 1
        
    elif key == ord("o") and recording_mode is None:
        
        open_samples[selected_finger] = []
        recording_mode = "open"
        sample_count = 0
        
        print(f"Recording OPEN: {Finger_Names[selected_finger]}")
        
    elif key == ord("t") and recording_mode is None:
        
        touch_samples[selected_finger] = []
        recording_mode = "touch"
        sample_count = 0
        
        print(f"Recording TOUCH: {Finger_Names[selected_finger]}")
        
    elif key == ord("c"):
        
        print("\nCalibration Results\n=======================")
        
        for i in range(4):
            if not open_samples[i] or not touch_samples[i]:
                
                print(f"{Finger_Names[i]}: Missing Measurements")
                continue
            open_median = statistics.median(open_samples[i])
            touch_median = statistics.median(touch_samples[i])
            
            if touch_median >= open_median:
                
                print(
                    f"{Finger_Names[i]}: Measurements overlap "
                    "or are reversed. Try recording again."
                )
                continue
            
            gap = open_median - touch_median
            
            press_threshold = (
                touch_median + open_median
            ) / 2
            
            release_threshold = (
                press_threshold + gap * 0.2
            )
            
            thresholds[i] = (
                press_threshold,
                release_threshold
            )
            
            print(f"\n{Finger_Names[i]}:")
            print(f" Open median:   {open_median:.3f}")
            print(f" Touch median:  {touch_median:.3f}")
            print(f" Press:         {press_threshold:.3f}")
            print(f" Release:  {release_threshold:.3f}")
            
        print("\n=====================================\n")
        

cap.release()
cv2.destroyAllWindows()
hands.close()
