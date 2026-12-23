import time

start_time = time.perf_counter()

import cv2
import mediapipe as mp
import math

print(f"Libraries imported: {time.perf_counter() - start_time:.2f}s", flush=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
print(f"MediaPipe initialised: {time.perf_counter() - start_time:.2f}s", flush=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print(f"Webcam opened: {time.perf_counter() - start_time:.2f}s", flush=True)
finger_names = ['Index', 'Middle', 'Ring', 'Pinky']
previous_finger_states = [False] * 4

while True:
    success, frame = cap.read()
    
    if not success:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    pressed_fingers = [False] * 4  
    
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        points = hand.landmark
        thumb = points[4]
        finger_tips = [8, 12, 16, 20]
        palm_width = math.dist((points[5].x, points[5].y), (points[17].x, points[17].y))
        for i, tip_index in enumerate(finger_tips):
            finger = points[tip_index]
            distance = math.dist((thumb.x, thumb.y), (finger.x, finger.y))
            relative_distance = distance / palm_width
            pressed_fingers[i] = relative_distance < 0.3
            cv2.putText(
                frame,
                f"{finger_names[i]}: {relative_distance:.2f}",
                (10, 30 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if pressed_fingers[i] else (255, 255, 255),
                2
            )
            if pressed_fingers[i] and not previous_finger_states[i]:
                print(f"{finger_names[i]} pressed")
        previous_finger_states = pressed_fingers.copy()
    else:
        previous_finger_states = [False] * 4
    cv2.imshow("Finger Tracking", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or cv2.getWindowProperty("Finger Tracking", cv2.WND_PROP_VISIBLE) < 1:
        break
cap.release()
cv2.destroyAllWindows()
hands.close()            