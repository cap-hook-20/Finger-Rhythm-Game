import os
import csv
import cv2
import mediapipe as mp
import math
import statistics
import time 
import random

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


#GAME AND TRACKING SETTINGS

Finger_Names = ['Index', 'Middle', 'Ring', 'Pinky']
Finger_Tips = [8, 12, 16, 20]

Finger_Joints = [
    (5, 6, 7),      # Index
    (9, 10, 11),    # Middle
    (13, 14, 15),   # Ring
    (17, 18, 19)    # Pinky
]
Finger_Colours = [
    (0, 0, 255),    # Index  | Red
    (255, 0, 0),    # Middle | Blue
    (255, 0, 255),  # Ring   | Purple
    (0, 200, 0),    # Pinky  | Green
]

#CALIBRATION MEASUREMENTS 
press_thresholds = [1.033, 1.474, 1.067, 1.329]
release_thresholds = [1.253, 1.831, 1.284, 1.700]

#Game settings
game_mode = True
debug_mode = False

score = 0 
streak = 0

target_finger = random.randrange(4)

previous_states = [False] * 4
pressed_fingers = [False] * 4

filters = None

Alpha = 0.40
Sample_Count = 60

selected_finger = 0

open_samples = [[] for _ in range(4)]
touch_samples = [[] for _ in range(4)]
open_angle_samples = [[] for _ in range(4)]
touch_angle_samples = [[] for _ in range(4)]

recording_mode = None
sample_count = 0

thresholds = [None] * 4

movement_samples = []
movement_recording = False
movement_start_time = None

movement_filename = "finger_movement_data.csv"



#Mediapipe Initialisation

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

#Coloured Hand Skeleton
def draw_hand(display_frame, points):
    
    height, width = display_frame.shape[:2]
    pixel_points = []
    for point in points:
        x = int(point[0] * width)
        y = int(point[1] * height)

        pixel_points.append((x, y))
        
    neutral_connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 9), (9, 13), (13, 17),
        (17, 0)
    ]
    for start, end in neutral_connections:
        
        cv2.line(
            display_frame,
            pixel_points[start],
            pixel_points[end],
            (190, 190, 190),
            2
        )
        
    finger_connections = [
        [(5, 6), (6, 7), (7, 8)],
        [(9, 10), (10, 11), (11, 12)],
        [(13, 14), (14, 15), (15, 16)],
        [(17, 18), (18, 19), (19, 20)]
    ]
    
    for i, connections in enumerate(finger_connections):
        
        colour = Finger_Colours[i]
        for start, end in connections:
            
            cv2.line(
                display_frame,
                pixel_points[start],
                pixel_points[end],
                colour,
                3
            )
            
    for i, position in enumerate(pixel_points):
        
        colour = (210, 210, 210)
        
        if i in Finger_Tips:
            
            finger_index = Finger_Tips.index(i)
            colour = Finger_Colours[finger_index]
            
        cv2.circle(
            display_frame,
            position,
            5,
            colour,
            -1
        )
        
        
def draw_game(display_frame):
    
    height, width = display_frame.shape[:2]
    
    #Score
    cv2.putText(
        display_frame,
        f"SCORE: {score}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )
    
    #Streak
    
    cv2.putText(
        display_frame,
        f"STREAK: {streak}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        2
    )

    colour = Finger_Colours[target_finger]
    box_size = 145
    box_x = width - box_size - 35
    box_y = 35

    cv2.rectangle(
        display_frame,
        (box_x, box_y),
        (box_x + box_size, box_y + box_size),
        colour,
        -1
    )


try:
    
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
        height, width = display_frame.shape[:2]
        
        distances = None
        angles = None
        
        #HAND TRACKING
        
        if results.multi_hand_landmarks:
            
            hand = results.multi_hand_landmarks[0]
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

            #Draw the skelton
            draw_hand(display_frame, points)
            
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
            
            previous_states = [False] * 4
            pressed_fingers = [False] * 4
            
        
        #Finger Press Detection
        
        if distances is not None:
            
            for i in range(4):
                
                if previous_states[i]:
                    
                    pressed_fingers[i] = (
                        distances[i] < release_thresholds[i]
                    )
                
                else:
                    
                    pressed_fingers[i] = (
                        distances[i] < press_thresholds[i]
                    )
                    
                if (
                    pressed_fingers[i]
                    and not previous_states[i]
                ):
                    
                    if game_mode:
                        
                        if i == target_finger:
                            
                            score += 10
                            streak += 1
                            
                            print(
                                f"Correct! {Finger_Names[i]} | "
                                f"Score: {score}"
                            )
                            
                            target_finger = random.randrange(4)
                            
                        else:
                            
                            streak = 0
                            
                            print(
                                f"Incorrect! Press the "
                                f"{Finger_Names[target_finger]} finger."
                            )
                            
                previous_states[i] = pressed_fingers[i]
        
        #Calibration Recording
        
        if (
            not game_mode
            and distances is not None
            and recording_mode is not None
        ):
            
            if recording_mode == "open":
                
                touch_samples[selected_finger].append(
                    distances[selected_finger]
                )
                
                touch_angle_samples[selected_finger].append(
                    angles[selected_finger]
                )
                
            sample_count += 1
            
            if sample_count >= Sample_Count:
                
                print(
                    f"{Finger_Names[selected_finger]}"
                    f"{recording_mode} recording complete."
                )
                
                recording_mode = None
                sample_count = 0
        
        #Movement Recording
        
        if (
            movement_recording
            and distances is not None
            and angles is not None
        ):
            
            timestamp = time.perf_counter() - movement_start_time
            
            sample = [timestamp]
            
            for i in range(4):
                
                sample.append(distances[i])
                sample.append(angles[i])
            
            movement_samples.append(sample)
            
        
        #Display game or calibratior
        
        if game_mode:
            
            draw_game(display_frame)
            
        else:
            
            cv2.putText(
                display_frame,
                f"Selected: {Finger_Names[selected_finger]}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            cv2.putText(
                display_frame,
                "CALIBRATION MODE",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        if debug_mode:
            
            cv2.putText(
                display_frame,
                "DEBUG: ON",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2   
            )
            
            if distances is not None:
                
                for i in range(4):
                    
                    y = 155 + i * 65
                    
                    colour = Finger_Colours[i]
                    
                    cv2.putText(
                        display_frame,
                        (
                            f"{Finger_Names[i]}  "
                            f"D: {distances[i]:.3f}  "
                            f"A: {angles[i]:.1f}"
                        ),
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        colour,
                        2
                    )
                    
                    state_text = (
                        "Pressed"
                        if pressed_fingers[i]
                        else "Open"
                    )
                    
                    cv2.putText(
                        display_frame,
                        state_text,
                        (width - 150, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        colour,
                        2
                    )
        
        if not game_mode:
            
            cv2.putText(
                display_frame,
                "1-4: Select | O: Open | T: Touch | C: Calculate",
                (10, display_frame.shape[0] - 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )
            
            cv2.putText(
                display_frame,
                "M: Movement Recording | G: Game",
                (10, display_frame.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )
            
        else:
            
            cv2.putText(
                display_frame,
                "G: Calibration | F1: Debug | ESC: Quit",
                (10, display_frame.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 180, 180),
                1
            )
        
        cv2.imshow("Finger Rhythm Game", display_frame)
        
        #Keyboard Input
        
        key = cv2.waitKeyEx(1)
        
        if key == 27 or cv2.getWindowProperty(
            "Finger Rhythm Game", cv2.WND_PROP_VISIBLE
        ) < 1:
            break
        
        if key == 7340032:
            
            debug_mode = not debug_mode
            
            print(
                f"Debug mode: "
                f"{'ON' if debug_mode else 'OFF'}"
            )
            
        key_char = key & 0xFF
        
        if key_char == ord("g"):
            game_mode = not game_mode
            
            previous_states = [False] * 4
            pressed_fingers = [False] * 4
            
            print(
                f"{'GAMEPLAY' if game_mode else 'CALIBRATION'} MODE"
            )
            
        #Calibration Controls 
        
        if not game_mode:
            
            if key_char in [
                ord("1"), ord("2"), ord("3"), ord("4")
            ]:
                
                selected_finger = int(chr(key_char)) - 1
                
            elif key_char == ord("o") and recording_mode is None:
                
                open_samples[selected_finger] = []
                open_angle_samples[selected_finger] = []
                
                recording_mode = "open"
                sample_count = 0
                
                print(
                    f"Recording OPEN: "
                    f"{Finger_Names[selected_finger]}" 
                )
            elif key_char == ord("t") and recording_mode is None:
                
                touch_samples[selected_finger] = []
                touch_angle_samples[selected_finger] = []
                
                recording_mode = "touch"
                sample_count = 0
                
                print(
                    f"Recording TOUCH: "
                    f"{Finger_Names[selected_finger]}"  
                )
            elif key_char == ord("c"):
                print(
                    "\nCalibration Results\n"
                )
                
                for i in range(4):
                    if (
                        not open_samples[i]
                        or not touch_samples[i]
                        or not open_angle_samples[i]
                        or not touch_angle_samples[i]
                    ):
                        print(
                            f"{Finger_Names[i]: }"
                            "Missing Measurements"
                        )
                        
                        continue
                    
                    open_median = statistics.median(
                        open_samples[i]
                    )
                    touch_median = statistics.median(
                        touch_samples[i]
                    )
                    open_angle_median = statistics.median(
                        open_angle_samples[i]
                    )
                    touch_angle_median = statistics.median(
                        touch_angle_samples[i]
                    )
                    if touch_median >= open_median:
                        
                        print(
                            f"{Finger_Names[i]}: "
                            "Measurements overlap or are reversed."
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
                    
                    press_thresholds[i] = press_threshold
                    release_thresholds[i] = release_threshold
                    
                    print(f"\n{Finger_Names[i]}:")
                    print(f" Open median:   {open_median:.3f}")
                    print(f" Touch median:  {touch_median:.3f}")
                    print(f" Press:         {press_threshold:.3f}")
                    print(f" Release:       {release_threshold:.3f}")
                    print(f" Open angle:    {open_angle_median:.3f}")
                    print(f" Touch angle:   {touch_angle_median:.3f}")
                    
                print("\n==========================\n")
                
            elif key_char == ord("m"):
                
                if not movement_recording:
                    
                    movement_samples = []
                    movement_start_time = time.perf_counter()
                    movement_recording = True
                    
                    print(
                        f"Started movement recording: "
                        f"{Finger_Names[selected_finger]}"
                    )
                    
                else:
                    
                    movement_recording = False
                    file_exists = os.path.exists(
                        movement_filename
                    )
                    
                    with open(
                        movement_filename,
                        "a",
                        newline=""
                    ) as file:
                        
                        writer = csv.writer(file)
                        
                        if not file_exists:
                            
                            writer.writerow([
                                "Finger",
                                "Time",
                                "Index_Distance",
                                "Index_Angle",
                                "Middle_Distance",
                                "Middle_Angle",
                                "Ring_Distance",
                                "Ring_Angle",
                                "Pinky_Distance",
                                "Pinky_Angle"
                            ])
                            
                        for sample in movement_samples:
                            
                            writer.writerow([
                                Finger_Names[selected_finger],
                                *sample
                            ])
                            
                    print(
                        f"Movement recording saved: "
                        f"{movement_filename}"
                    )
                    print(
                        f"Frames recorded: "
                        f"{len(movement_samples)}"
                    )
                    
finally:
    
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
