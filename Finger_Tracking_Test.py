#FINGER TRACKING TESTS
#==========================


#IMPORTS

import time

start_time = time.perf_counter()

import cv2
import mediapipe as mp
import math

print(f"Libraries imported: {time.perf_counter() - start_time:.2f}s", flush=True)


#SETTINGS 

Camera_Index = 0
Detection_Confidence = 0.7
Tracking_Confidence = 0.7

# Smoothing Strength (Lower = smoother but slower, Higher = faster but more jittery)
alpha = 0.40

#Finger Press Thresholds (Lower = more sensitive, Higher = less sensitive)
Press_Threshold = [0.548, 0.510, 0.436, 0.563]
Release_Threshold = [0.605, 0.573, 0.508, 0.629]

Finger_Names = ['Index', 'Middle', 'Ring', 'Pinky']
Finger_Tips = [8, 12, 16, 20]


#INITIALISE MEDIAPIPE HANDS

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

print(
    f"MediaPipe initialised: {time.perf_counter() - start_time:.2f}s",
    flush=True
)


#INITIALISE WEBCAM AND TRACKING VARIABLES

#CAP_DSHOW improves webcam startup on Windows.
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print(
    f"Webcam opened: {time.perf_counter() - start_time:.2f}s",
    flush=True
)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

#Stores whether each finger was pressed in the previous frame.
previous_states = [False] * 4

#Stores the smoothed 3D coordinates of the 21 hand landmarks.
#Starts at none and is initialised when the first hand is detected.
smoothed_points = None


#MAIN TRACKING LOOP

while True:
    
    #Capture webcam frame
    #=========================
    
    success, frame = cap.read()
    
    if not success:
        print("Failed to capture webcam frame.")
        break
    
    #Mirror the camera image.
    frame = cv2.flip(frame, 1)    
    
    #Convert BGR to RGB for MediaPipe.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #Process the image and detect hand landmarks.
    results = hands.process(rgb)


    #Prepare display
    #=========================
    
    #Black background instead of webcam feed.
    display_frame = frame.copy()
    display_frame[:] = 0
    
    #Reset finger states for the current frame.
    pressed_fingers = [False] * 4
    
    
    #PROCESS HAND LANDMARKS
    #=========================
    
    if results.multi_hand_landmarks:
        
        #Get the first detected hand.
        hand = results.multi_hand_landmarks[0]
        
        #Draw the hand skeleton.
        mp_draw.draw_landmarks(
            display_frame, hand, mp_hands.HAND_CONNECTIONS
        )
        
        #Get the raw landmark coordinates.
        raw_points = hand.landmark
        
        
        #Smooth Landmark Positions.
        #=========================
        
        if smoothed_points is None:
            
            #Initialize smoothed_points with the first detected frame.
            smoothed_points = [
                [p.x, p.y, p.z]
                for p in raw_points
            ]
        
        else:
            
            #Apply exponential moving average to all 21 landmarks.
            for i, p in enumerate(raw_points):
                
                #Smooth X coordinate.
                smoothed_points[i][0] = (
                    alpha * p.x
                    + (1 - alpha) * smoothed_points[i][0]
                )   
                
                #Smooth Y coordinate. 
                smoothed_points[i][1] = (
                    alpha * p.y
                    + (1 - alpha) * smoothed_points[i][1]
                )  
                
                #Smooth Z coordinate.
                smoothed_points[i][2] = (
                    alpha * p.z
                    + (1 - alpha) * smoothed_points[i][2]
                )
        
        #Use smoothed points for calculations.
        points = smoothed_points
        
        
        #Calculate Palm Width
        #=========================
        
        #Distance between index and pinky knuckles.
        palm_width = math.dist(points[5], points[17])
        if palm_width < 0.001:
            continue #Skip frame to avoid division by zero.
        
        
        #Calculate Fingertip Distances.
        #=========================
        
        thumb = points[4]
        
        for i, tip_index in enumerate(Finger_Tips):
            
            finger = points[tip_index]
            
            #Calculate 3D distance between thumb and fingertip.
            distance = math.dist(thumb[:2], finger[:2])
            
            #Normalize distance to palm width.
            relative_distance = distance / palm_width
            
            
            #Detect Finger Presses.
            #=========================

            if previous_states[i]:
                
                pressed_fingers[i] = relative_distance < Release_Threshold[i]
                
            else:
                pressed_fingers[i] = relative_distance < Press_Threshold[i]
                
                
            #Display Finger States.
            #=========================
            
            colour = (
                (0, 255, 0)
                if pressed_fingers[i]
                else (255, 255, 255)
            )
            
            cv2.putText(
                display_frame,
                f"{Finger_Names[i]}: {relative_distance:.2f}",
                (10, 30 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2
            )
            
            
            #Detect New Presses.
            #=========================
            
            #Only if a finger changed from released to pressed.
            if pressed_fingers[i] and not previous_states[i]:
                print(f"{Finger_Names[i]} pressed")
                
        #Save the current finger states for the next frame.        
        previous_states = pressed_fingers.copy()
    
    
    
    else:
        
        #Reset tracking if the hand is lost.
        previous_states = [False] * 4
        smoothed_points = None
        
        
    #DISPLAY CAMERA WINDOW
    #=========================
    
    cv2.imshow("Finger Tracking", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    #Exit if ESC is pressed or window is closed.
    if key == 27 or cv2.getWindowProperty(
        "Finger Tracking", cv2.WND_PROP_VISIBLE
    ) < 1:
        break


#CLEANUP 
#=========================
    
cap.release()
cv2.destroyAllWindows()
hands.close()

print("Program Closed.")         