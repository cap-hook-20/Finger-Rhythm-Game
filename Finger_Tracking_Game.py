import os
import json
import math
import random
import statistics
import time
import cv2
import mediapipe as mp
import numpy as np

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

#SETTINGS

NAMES = ['Index', 'Middle', 'Ring', 'Pinky']
TIPS = [8, 12, 16, 20]
JOINTS = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]
COLOURS = [(90, 90, 255), (255, 170, 60), (230, 110, 200), (120, 220, 90)]  # BGR

MIN_CUTOFF = 1.5 #+ if laggy when slow, - if jittery
BETA = 15.0      #+ if fast taps still lag
PRESS_AT = [0.35, 0.25, 0.25, 0.35]  #0 = touching 1= open
RELEASE_AT = 0.55
SAMPLES = 40
WIDTH, HEIGHT, PANEL = 960, 720, 150
WINDOW = "Finger Tracking Game"
CAL_FILE = "calibration.json"
FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE, GREY, DARK = (245, 245, 245), (150, 150, 150), (32, 26, 24)


def load_calibration():
    try:
        with open(CAL_FILE) as f:
            data = json.load(f)
        return data["open"], data["touch"]
    except (OSError, ValueError, KeyError):
        return None

def closeness(distance, opened, touched):
    return (opened - distance) / max(opened - touched, 1e-6)

def update_press(active, distances, calibration):
    opened, touched = calibration
    scores = [closeness(distances[i], opened[i], touched[i]) for i in range(4)]
    if active is not None:
        if scores[active] > 1 - RELEASE_AT:
            return active, None
        active = None
    best = max(range(4), key=lambda i: scores[i] - (1 - PRESS_AT[i]))
    if scores[best] >= 1 - PRESS_AT[best]:
        return best, best
    return active, None

def text(img, msg, x, y, scale=0.6, colour=WHITE, centre=False):
    if centre:
        x -= cv2.getTextSize(msg, FONT, scale, 1)[0][0] // 2 
    cv2.putText(img, msg, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)

def card(img, x, y, w, h, colour=(60, 52, 48), alpha=0.75, radius=16):
    roi = img[y:y + h, x:x + w]
    layer = roi.copy()
    r = radius
    cv2.rectangle(layer, (r, 0), (w - r, h), colour, -1 )
    cv2.rectangle(layer, (0, r), (w, h - r), colour, -1 )
    for cx in (r, w -r):
        for cy in (r, h - r):
            cv2.circle(layer, (cx, cy), r, colour, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0, roi)

def draw_hand(img, points, target):
    px = [(int(p.x * WIDTH), int(p.y * HEIGHT)) for p in points]
    for a, b in mp.solutions.hands.HAND_CONNECTIONS:
        cv2.line(img, px[a], px[b], (210, 210, 210), 2, cv2.LINE_AA)
    cv2.circle(img, px[4], 11, WHITE, -1, cv2.LINE_AA)
    for i, tip in enumerate(TIPS):
        cv2.circle(img, px[tip], 11, COLOURS[i], -1, cv2.LINE_AA)
        if i == target:
            cv2.circle(img, px[tip], 22, COLOURS[i], 3, cv2.LINE_AA)

def draw_lanes(canvas, levels, target, active):
    w = WIDTH // 4
    for i in range(4):
        x, y = i * w + 10, HEIGHT + 12
        lit = i == target
        card(
            canvas, x, y, w -20,
            PANEL - 24, 
            COLOURS[i] if lit else (60, 52, 48),
            0.9
        )
        text(
            canvas, NAMES[i].upper(),
            x + (w - 20) // 2,
            y + 45, 0.8, WHITE, True
        )
        status = "PRESSED" if i == active else ("TAP!" if lit else "")
        text(
            canvas, status,
            x + (w - 20) // 2,
            y + 80, 0.6, WHITE, True
        )
        cv2.rectangle(
            canvas, (x + 18, y + 98), (x + w - 38, y + 108),
            DARK, -1
        )
        if fill := int((w - 56) * min(max(levels[i], 0), 1)):
            cv2.rectangle(
                canvas, (x + 18, y + 98), (x + 18 + fill, y + 108),
                WHITE, -1
            )

def calibration_steps():
    return [None] + list(range(4))

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    
    hands = mp.solutions.hands.Hands(
        max_num_hands=1, model_complexity=0,
        min_detection_confidence=0.6, min_tracking_confidence=0.5
    )
    
    calibration = load_calibration()
    steps = [] if calibration else calibration_steps()
    samples, opened, touched = [], [], []
    wait_until = None
    
    score = streak = best_streak = 0
    target = random.randrange(4)
    active = filters = None
    lost = 0
    flash_until, flash_colour = 0, WHITE
    debug = False
    show_camera = True
    fps, last = 30.0, time.perf_counter()
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to capture webcam frame.")
                break
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            
            frame = cv2.flip(frame, 1)
            aspect = frame.shape[1] / frame.shape[0]
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            canvas = np.full((HEIGHT + PANEL, WIDTH, 3), DARK, np.uint8)
            if show_camera:
                canvas[:HEIGHT] = (cv2.resize(frame, (WIDTH, HEIGHT)) * 0.45).astype(np.uint8)
            
            distances = angles = None
            if results.multi_hand_landmarks:
                lost = 0
                raw = results.multi_hand_landmarks[0].landmark
                if filters is None:
                    filters = [[OneEuroFilter(MIN_CUTOFF, BETA) for _ in range(3)] for _ in range(21)]
                
                points = [[filters[i][j].filter(v, now) for j, v in 
                           enumerate((p.x * aspect, p.y, p.z * aspect))]
                        for i, p in enumerate(raw)]
                
                draw_hand(canvas, raw, None if steps else target)
                palm = math.dist(points[5], points[17])
                if palm > 0.001:
                    distances = [math.dist(points[4], points[t]) / palm for t in TIPS]
                    angles = [calculate_angle(*(points[k] for k in j)) for j in JOINTS]
                    
            else:
                lost += 1
                if lost > 5:
                    filters = active = None
            
            levels = [0, 0, 0, 0,]
            if steps:
                finger = steps[0]
                prompt = ("Hold your hand open" if finger is None 
                        else f"Touch thumb to {NAMES[finger]} and hold")
                ready = wait_until is not None and now >= wait_until
                if ready and distances:
                    samples.append(distances)
                card(canvas, 130, 30, 700, 130)
                text(canvas, prompt, WIDTH // 2, 80, 1.0,
                    WHITE if finger is None else COLOURS[finger], True)
                status = (f"Recording {100 * len(samples)// SAMPLES}%" if ready
                        else "Get ready..." if wait_until is not None
                        else "Get in position, then press SPACE")
                if not distances:
                    status = "Show your hand to the camera"
                text(canvas, status, WIDTH // 2, 130, 0.7, GREY, True)
                if len(samples) >= SAMPLES:
                    medians = [statistics.median(c) for c in zip(*samples)]
                    if finger is None:
                        opened, touched = medians, []
                    else:
                        touched.append(medians[finger])
                    steps.pop(0)
                    samples = []
                    wait_until = None
                    if not steps:
                        if all(o - t > 0.15 for o, t in zip(opened, touched)):
                            calibration = (opened, touched)
                            with open(CAL_FILE, "w") as f:
                                json.dump({"open": opened, "touch": touched}, f)
                        else:
                            print("Open and touch too similar, trying again.")
                            steps = calibration_steps()
                            
            elif calibration:
                if distances:
                    levels = [closeness(distances[i], calibration[0][i], calibration[1][i])
                            for i in range(4)]
                    active, pressed = update_press(active, distances, calibration)
                    if pressed is not None:
                        if pressed == target:
                            score += 10
                            streak += 1
                            best_streak = max(best_streak, streak)
                            flash_colour = COLOURS[target]
                            target = random.choice([i for i in range(4) if i != target])
                        else:
                            streak = 0 
                            flash_colour = (40, 40, 220)
                        flash_until = now + 0.15
                    
                card(canvas, 20, 20, 210, 100)
                text(canvas, "SCORE", 38, 50, 0.5, GREY)
                text(canvas, str(score), 38, 100, 1.4)
                card(canvas, WIDTH - 230, 20, 210, 100)
                text(canvas, "STREAK", WIDTH - 212, 50, 0.5, GREY)
                text(canvas, str(streak), WIDTH - 212, 100, 1.4)
                text(canvas, f"best {best_streak}", WIDTH - 115, 100, 0.5, GREY)
                if distances is None:
                    text(canvas, "Show your hand", WIDTH // 2, HEIGHT // 2, 1.0, WHITE, True)
                if now < flash_until:
                    cv2.rectangle(canvas, (0, 0), (WIDTH - 1, HEIGHT - 1), flash_colour, 14)
                
            draw_lanes(canvas, levels, None if steps else target, active)
            
            if debug: 
                text(canvas, f"FPS {fps:.0f}", 30, 155)
                if distances:
                    for i in range(4):
                        text(canvas, f"{NAMES[i]}  D {distances[i]:.2f}  A {angles[i]:.0f}",
                             30, 185 + i * 28, 0.55, COLOURS[i])
            hint = "R: Recalibrate | V: Camera | D: Debug | ESC: Quit"
            text(canvas, hint, WIDTH // 2, HEIGHT - 16, 0.5, GREY, True)
            cv2.imshow(WINDOW, canvas)
            
            key = cv2.waitKey(1) & 0xFF
            if ord("A") <= key <= ord("Z"):
                key += 32
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("d"):
                debug = not debug
            elif key == ord("v"):
                show_camera = not show_camera
            elif key == ord("r"):
                steps, samples, active = calibration_steps(), [], None
                wait_until = None
            elif key == ord(" ") and steps and wait_until is None:
                wait_until = now + 1
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()

if __name__ == "__main__":
    main()