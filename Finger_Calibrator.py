import cv2
import mediapipe as mp
import math
import statistics
import time 

class LowPassFilter:
    def __init__(self):
        self.previous_value = None
        
    def filter(self, value, alpha):
        if self.previous_value is None:
            self.previous_value = value
            
        else:
            self.previous_value = (
                alpha * value
                + (1 - alpha) * self.previous_value
            )
        
        return self.previous_value
class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        
        self.value_filter = LowPassFilter()
        self.derivative_filter = LowPassFilter()
        
        self.previous_raw = None
        self.previous_time = None
        
    def smoothing_alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    def filter(self, value, timestamp):
        
        if self.previous_time is None:
            self.previous_time = timestamp
            self.previous_raw = value
            return self.value_filter.filter(value, 1.0)
        
        dt = max(timestamp - self.previous_time, 0.000001)
        
        derivative = (value - self.previous_raw)/dt
        
        derivative_alpha = self.smoothing_alpha(
            self.d_cutoff, dt
        )
        
        filtered_derivative = self.derivative_filter.filter(
            derivative, derivative_alpha
        )
        
        cutoff = (
            self.min_cutoff
            + self.beta * abs(filtered_derivative)
        )
        
        value_alpha = self.smoothing_alpha(cutoff, dt)
        filtered_value = self.value_filter.filter(
            value, value_alpha
        )
        
        self.previous_raw = value
        self.previous_time = timestamp
        
        return filtered_value

def calculate_angle(a, b, c):
    
    # Vectors from the middle point.
    ba = [a[i] - b[i] for i in range(3)] 
    bc = [c[i] - b[i] for i in range(3)]
    
    # Dot Product.
    dot_product = sum(
        ba[i] * bc[i] for i in range(3)
    )
    
    #Vector magnitudes.
    magnitude_ba = math.sqrt(sum(x*x for x in ba))
    magnitude_bc = math.sqrt(sum(x*x for x in bc))
    
    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0
    
    cosine = dot_product / (magnitude_ba * magnitude_bc)
    
    #keep cosine in valid range:
    cosine = max(-1, min(1, cosine))
    
    return math.degrees(math.acos(cosine))

Alpha = 0.40
Sample_Count = 60

Finger_Names = ['Index', 'Middle', 'Ring', 'Pinky']
Finger_Tips = [8, 12, 16, 20]
Finger_Joints = [
    (5, 6, 7),      #Index
    (9, 10, 11),    #Middle
    (13, 14, 15),   #Ring
    (17, 18, 19)    #Pinky
]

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

filters = None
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
        
        if filters is None:
            filters = [
                [
                    OneEuroFilter(
                        min_cutoff=1.0,
                        beta=0.6,
                        d_cutoff=1.0
                    )
                    for _ in range(3)
                ]
                for _ in range(21)
            ]
            
        timestamp = time.perf_counter()
        
        points = [
            [
                filters[i][j].filter(value, timestamp)
                for j, value in enumerate((p.x, p.y, p.z))
            ]
            for i, p in enumerate(raw_points)
        ]

        
        palm_width = math.dist(points[5], points[17])
        
        if palm_width > 0.001:
            
            thumb = points[4]
            
            distances = []
            angles = []
            
            #Fingertip distances
            for tip_index in Finger_Tips:
                
                finger = points[tip_index]
                
                distance = math.dist(thumb, finger)
                
                distances.append(distance/palm_width)
            
            #Joint angles.
            for joint_indices in Finger_Joints:
                
                a, b, c = [
                    points[index] for index in joint_indices
                ]
                
                angle = calculate_angle(a, b, c)
                angles.append(angle)
                
    
    else:
        
        filters = None
        
    cv2.putText(
        display_frame,
        f"Selected: {Finger_Names[selected_finger]}",
        (10,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )    
    
    if distances is not None:
        
        for i in range(4):
            
            cv2.putText(
                display_frame,
                f"{Finger_Names[i]} Distance: {distances[i]:.3f}",
                (10, 70 + i*40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"{Finger_Names[i]} Angle: {angles[i]:.1f}",
                (330, 70 + i * 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )
        
        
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
