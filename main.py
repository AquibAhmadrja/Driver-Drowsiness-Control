"""
Advanced Drowsiness Detection System using MediaPipe
Features: Fast, accurate, works with glasses, scale-invariant
"""

import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance
from collections import deque
import pygame
import time

# ==================== CONFIGURATION ====================

# Calibration
CALIBRATION_FRAMES = 45  # 1.5 seconds

# Detection thresholds (will be adaptive)
EAR_THRESHOLD_RATIO = 0.75
MAR_THRESHOLD_RATIO = 1.6

# Head pose
HEAD_PITCH_DOWN_THRESHOLD = 15  # Degrees - looking down
HEAD_PITCH_UP_THRESHOLD = -10   # Degrees - looking up

# Frame requirements
EAR_CONSEC_FRAMES = 15
MAR_CONSEC_FRAMES = 15
FACE_LOST_FRAMES = 12

# Smoothing
EAR_BUFFER_SIZE = 5
MAR_BUFFER_SIZE = 5

# Alarm
ALARM_PATH = "alarm.mp3"
ALARM_COOLDOWN = 2.0

# MediaPipe Face Mesh landmark indices
# Left eye: [33, 160, 158, 133, 153, 144]
# Right eye: [362, 385, 387, 263, 373, 380]
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Mouth: outer lips
MOUTH_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]

# Face landmarks for head pose
FACE_OVAL_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                     397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                     172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


# ==================== MEDIAPIPE SETUP ====================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ==================== UTILITY CLASSES ====================

class QuickCalibrator:
    """Fast calibration"""
    
    def __init__(self, frames_needed=45):
        self.frames_needed = frames_needed
        self.ear_samples = []
        self.mar_samples = []
        self.is_calibrated = False
        self.ear_threshold = None
        self.mar_threshold = None
        self.ear_baseline = None
        self.mar_baseline = None
    
    def add_sample(self, ear, mar):
        if len(self.ear_samples) < self.frames_needed:
            self.ear_samples.append(ear)
            self.mar_samples.append(mar)
            
            if len(self.ear_samples) == self.frames_needed:
                self._finalize()
    
    def _finalize(self):
        ear_sorted = sorted(self.ear_samples)
        mar_sorted = sorted(self.mar_samples)
        
        start_idx = len(ear_sorted) // 10
        end_idx = len(ear_sorted) - start_idx
        
        ear_clean = ear_sorted[start_idx:end_idx]
        mar_clean = mar_sorted[start_idx:end_idx]
        
        self.ear_baseline = np.mean(ear_clean)
        self.mar_baseline = np.mean(mar_clean)
        
        self.ear_threshold = self.ear_baseline * EAR_THRESHOLD_RATIO
        self.mar_threshold = self.mar_baseline * MAR_THRESHOLD_RATIO
        
        self.is_calibrated = True
        print(f"\n✅ Calibration Complete!")
        print(f"   EAR: baseline={self.ear_baseline:.3f}, threshold={self.ear_threshold:.3f}")
        print(f"   MAR: baseline={self.mar_baseline:.3f}, threshold={self.mar_threshold:.3f}\n")
    
    def progress(self):
        return len(self.ear_samples) / self.frames_needed


class SimpleFilter:
    """Median filter"""
    
    def __init__(self, size=5):
        self.buffer = deque(maxlen=size)
    
    def add(self, value):
        self.buffer.append(value)
    
    def get(self):
        if not self.buffer:
            return 0.0
        return float(np.median(list(self.buffer)))


class SimpleAlarm:
    """Alarm system"""
    
    def __init__(self, path):
        self.last_time = 0
        self.cooldown = ALARM_COOLDOWN
        pygame.mixer.init()
        
        try:
            self.sound = pygame.mixer.Sound(path)
            print("Alarm sound loaded")
        except:
            self.sound = None
            print("⚠️  No alarm sound")
    
    def play(self, priority=False):
        now = time.time()
        if priority or (now - self.last_time) > self.cooldown:
            if self.sound:
                self.sound.play()
            self.last_time = now


# ==================== DETECTION FUNCTIONS ====================

def extract_landmarks(face_landmarks, indices, frame_shape):
    """Extract landmark coordinates from MediaPipe results"""
    h, w = frame_shape[:2]
    landmarks = []
    for idx in indices:
        landmark = face_landmarks.landmark[idx]
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        landmarks.append([x, y])
    return np.array(landmarks)


def calculate_ear(eye):
    """Calculate Eye Aspect Ratio"""
    # Vertical distances
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    
    # Horizontal distance
    C = distance.euclidean(eye[0], eye[3])
    
    if C == 0:
        return 0.0
    
    ear = (A + B) / (2.0 * C)
    return ear


def calculate_mar(mouth):
    """Calculate Mouth Aspect Ratio"""
    # Vertical distances
    A = distance.euclidean(mouth[2], mouth[8])
    B = distance.euclidean(mouth[3], mouth[9])
    C = distance.euclidean(mouth[4], mouth[10])
    
    # Horizontal distance
    D = distance.euclidean(mouth[0], mouth[6])
    
    if D == 0:
        return 0.0
    
    mar = (A + B + C) / (2.0 * D)
    return mar


def estimate_head_pose(face_landmarks, frame_shape):
    """
    Estimate head pose using MediaPipe landmarks
    Returns: pitch (positive = down, negative = up)
    """
    h, w = frame_shape[:2]
    
    # Key facial landmarks for pose estimation
    nose_tip = face_landmarks.landmark[1]
    chin = face_landmarks.landmark[152]
    forehead = face_landmarks.landmark[10]
    left_eye = face_landmarks.landmark[33]
    right_eye = face_landmarks.landmark[263]
    
    # Convert to pixel coordinates
    nose_y = nose_tip.y * h
    chin_y = chin.y * h
    forehead_y = forehead.y * h
    eye_y = (left_eye.y + right_eye.y) / 2 * h
    
    # Calculate face height and nose position
    face_height = chin_y - forehead_y
    
    if face_height == 0:
        return 0.0, 'normal'
    
    # Nose position relative to eyes
    nose_to_eye_distance = nose_y - eye_y
    chin_to_nose_distance = chin_y - nose_y
    
    # Calculate pitch
    nose_ratio = nose_to_eye_distance / face_height
    pitch = (nose_ratio - 0.25) * 80
    
    # Determine head tilt
    if pitch > HEAD_PITCH_DOWN_THRESHOLD:
        tilt = 'down'
    elif pitch < HEAD_PITCH_UP_THRESHOLD:
        tilt = 'up'
    else:
        tilt = 'normal'
    
    return float(pitch), tilt


# ==================== UI FUNCTIONS ====================

def draw_landmarks_on_frame(frame, face_landmarks, frame_shape):
    """Draw eye and mouth landmarks"""
    h, w = frame_shape[:2]
    
    # Extract and draw eyes
    left_eye = extract_landmarks(face_landmarks, LEFT_EYE_INDICES, frame_shape)
    right_eye = extract_landmarks(face_landmarks, RIGHT_EYE_INDICES, frame_shape)
    mouth = extract_landmarks(face_landmarks, MOUTH_INDICES, frame_shape)
    
    # Draw contours
    cv2.polylines(frame, [left_eye], True, (0, 255, 0), 1)
    cv2.polylines(frame, [right_eye], True, (0, 255, 0), 1)
    cv2.polylines(frame, [mouth], True, (0, 255, 0), 1)


def draw_ui(frame, ear, mar, pitch, head_tilt, calibrator, 
            ear_count, mar_count, face_count, fps):
    """Draw UI overlay"""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 160), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    y = 30
    
    # Calibration status
    if not calibrator.is_calibrated:
        progress = int(calibrator.progress() * 100)
        text = f"CALIBRATING: {progress}% - Keep eyes OPEN"
        color = (0, 200, 255)
        bar_w = int((w - 40) * calibrator.progress())
        cv2.rectangle(frame, (20, 45), (20 + bar_w, 55), (0, 255, 0), -1)
    else:
        text = "MONITORING ACTIVE"
        color = (0, 255, 0)
    
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    y += 45
    
    # Metrics
    ear_color = (0, 0, 255) if ear_count > 0 else (0, 255, 0)
    mar_color = (0, 165, 255) if mar_count > 0 else (0, 255, 0)
    
    cv2.putText(frame, f"EAR: {ear:.3f} [{ear_count}/{EAR_CONSEC_FRAMES}]", 
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)
    
    cv2.putText(frame, f"MAR: {mar:.3f} [{mar_count}/{MAR_CONSEC_FRAMES}]", 
                (w//2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mar_color, 2)
    y += 30
    
    # Head position
    head_color = (0, 0, 255) if head_tilt == 'down' else (0, 255, 0)
    pitch_text = f"Head: {head_tilt.upper()} (pitch: {pitch:.1f}°)"
    cv2.putText(frame, pitch_text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, head_color, 2)
    
    # Face status
    if face_count > 0:
        face_text = f"Face Lost: {face_count}/{FACE_LOST_FRAMES}"
        face_color = (0, 0, 255)
    else:
        face_text = "Face: OK"
        face_color = (0, 255, 0)
    
    cv2.putText(frame, face_text, (w//2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, face_color, 2)
    y += 30
    
    # FPS and controls
    cv2.putText(frame, f"FPS: {fps:.0f} | Q:Quit R:Reset", 
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


def draw_alert(frame, alert_type):
    """Draw large alert message"""
    h, w = frame.shape[:2]
    
    alerts = {
        'drowsy': ("DROWSINESS ALERT!", (0, 0, 255)),
        'face_lost': ("DRIVER NOT VISIBLE!", (0, 0, 200)),
        'yawn': ("YAWNING DETECTED!", (0, 165, 255))
    }
    
    if alert_type not in alerts:
        return
    
    text, color = alerts[alert_type]
    
    pulse = int(20 * abs(np.sin(time.time() * 5)))
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.0
    thickness = 4
    
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    
    x = (w - tw) // 2
    y = h - 100
    
    cv2.rectangle(frame, (x - 30 - pulse, y - th - 30),
                 (x + tw + 30 + pulse, y + 30), color, -1)
    
    cv2.rectangle(frame, (x - 30 - pulse, y - th - 30),
                 (x + tw + 30 + pulse, y + 30), (255, 255, 255), 4)
    
    cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)


# ==================== MAIN PROGRAM ====================

def main():
    """Main detection loop with MediaPipe"""
    
    print("\n" + "=" * 70)
    print(" DROWSINESS DETECTION with MediaPipe")
    print("=" * 70)
    print("\n Features:")
    print("  • MediaPipe Face Mesh (478 landmarks)")
    print("  • Works with glasses")
    print("  • Fast and accurate")
    print("  • Scale-invariant detection")
    print("\nInitializing...\n")
    
    # Initialize MediaPipe Face Mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize components
    calibrator = QuickCalibrator(CALIBRATION_FRAMES)
    ear_filter = SimpleFilter(EAR_BUFFER_SIZE)
    mar_filter = SimpleFilter(MAR_BUFFER_SIZE)
    alarm = SimpleAlarm(ALARM_PATH)
    
    # Counters
    ear_count = 0
    mar_count = 0
    face_lost_count = 0
    frame_count = 0
    was_face_present = False
    
    # Video capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return
    
    print(" System ready!")
    print("\n Instructions:")
    print("   • Calibration: Look at camera, eyes OPEN (1.5 sec)")
    print("   • Detection: Eyes closed + HEAD DOWN = alert")
    print("   • Q = Quit, R = Recalibrate\n")
    
    print("Starting...\n")
    
    fps_time = time.time()
    fps = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # FPS calculation
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_time)
            fps_time = time.time()
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = face_mesh.process(rgb_frame)
        
        # Check if face detected
        face_present = results.multi_face_landmarks is not None
        
        if face_present:
            was_face_present = True
            face_lost_count = 0
        else:
            if was_face_present:
                face_lost_count += 1
        
        # Default values
        alert = None
        ear = 0.0
        mar = 0.0
        pitch = 0.0
        head_tilt = 'normal'
        
        # Process face
        if face_present:
            face_landmarks = results.multi_face_landmarks[0]
            
            # Extract landmarks
            left_eye = extract_landmarks(face_landmarks, LEFT_EYE_INDICES, frame.shape)
            right_eye = extract_landmarks(face_landmarks, RIGHT_EYE_INDICES, frame.shape)
            mouth = extract_landmarks(face_landmarks, MOUTH_INDICES, frame.shape)
            
            # Calculate metrics
            ear = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2.0
            mar = calculate_mar(mouth)
            
            # Filter
            ear_filter.add(ear)
            mar_filter.add(mar)
            ear = ear_filter.get()
            mar = mar_filter.get()
            
            # Calibration
            if not calibrator.is_calibrated:
                calibrator.add_sample(ear, mar)
            
            # Head pose
            pitch, head_tilt = estimate_head_pose(face_landmarks, frame.shape)
            
            # Draw landmarks
            draw_landmarks_on_frame(frame, face_landmarks, frame.shape)
            
            # Detection (after calibration)
            if calibrator.is_calibrated:
                # Drowsiness: Low EAR + HEAD DOWN
                if ear < calibrator.ear_threshold:
                    if head_tilt == 'down':
                        ear_count += 1
                        if ear_count >= EAR_CONSEC_FRAMES:
                            alert = 'drowsy'
                            alarm.play()
                    else:
                        ear_count = max(0, ear_count - 1)
                else:
                    ear_count = max(0, ear_count - 3)
                
                # Yawning
                if mar > calibrator.mar_threshold:
                    mar_count += 1
                    if mar_count >= MAR_CONSEC_FRAMES:
                        alert = 'yawn'
                        alarm.play()
                else:
                    mar_count = max(0, mar_count - 2)
        
        # Face loss alert
        if face_lost_count >= FACE_LOST_FRAMES and calibrator.is_calibrated:
            alert = 'face_lost'
            alarm.play(priority=True)
        
        # Draw UI
        draw_ui(frame, ear, mar, pitch, head_tilt, calibrator,
               ear_count, mar_count, face_lost_count, fps)
        
        # Draw alert
        if alert:
            draw_alert(frame, alert)
        
        cv2.imshow("Drowsiness Detection - MediaPipe", frame)
        
        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("🔄 Recalibrating...")
            calibrator = QuickCalibrator(CALIBRATION_FRAMES)
            ear_filter = SimpleFilter(EAR_BUFFER_SIZE)
            mar_filter = SimpleFilter(MAR_BUFFER_SIZE)
            ear_count = mar_count = face_lost_count = 0
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    pygame.mixer.quit()
    print("\n System stopped\n")


if __name__ == "__main__":
    import os
    
    print("\n" + "=" * 70)
    print("REQUIREMENTS")
    print("=" * 70)
    print("\n Install packages:")
    print("   pip install opencv-python mediapipe scipy pygame numpy")
    
    if not os.path.exists(ALARM_PATH):
        print(f"\nOptional: {ALARM_PATH} not found")
    
    print("\n" + "=" * 70 + "\n")
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n Stopped by user\n")
    except Exception as e:
        print(f"\n Error: {e}\n")
        import traceback
        traceback.print_exc()