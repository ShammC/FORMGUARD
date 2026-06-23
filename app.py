from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import math
import time
from threading import Lock
import mediapipe as mp


class PoseDetector:


    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.4,
            smooth_landmarks=True
        )
        self.lm_list = []

        # Key landmark indices
        self.major_ids = [
            0,          # nose
            2, 5,       # eyes
            11, 12,     # shoulders
            13, 14,     # elbows
            15, 16,     # wrists
            23, 24,     # hips
            25, 26,     # knees
            27, 28,     # ankles
            29, 30, 31, 32  # feet
        ]

        # Skeleton connections
        self.key_lines = [
            (11, 13), (12, 14),     # upper arms
            (13, 15), (14, 16),     # forearms
            (11, 12),               # shoulders
            (11, 23), (12, 24),     # torso
            (23, 25), (24, 26),     # thighs
            (25, 27), (26, 28),     # shins
            (11, 0), (12, 0)        # neck
        ]

    def process(self, img, draw_skeleton=True):
        """Run pose detection on a frame."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.pose.process(img_rgb)
        self.lm_list = []

        if results.pose_landmarks:
            h, w, _ = img.shape
            for i, lm in enumerate(results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lm_list.append([i, cx, cy])

            if draw_skeleton:
                self.draw_skeleton(img, self.lm_list)

        return img, results.pose_landmarks is not None

    def draw_skeleton(self, img, lm_list):
        """Draw skeleton lines and joint markers."""
        for start, end in self.key_lines:
            if start < len(lm_list) and end < len(lm_list):
                x1, y1 = lm_list[start][1:]
                x2, y2 = lm_list[end][1:]
                cv2.line(img, (x1, y1), (x2, y2), (100, 255, 100), 2)

        for idx in self.major_ids:
            if idx < len(lm_list):
                cx, cy = lm_list[idx][1:]
                if idx in [11, 12]:
                    color = (0, 255, 255)   # shoulders
                elif idx in [23, 24]:
                    color = (0, 255, 100)   # hips
                elif idx in [25, 26]:
                    color = (100, 100, 255) # knees
                else:
                    color = (200, 200, 200)
                cv2.circle(img, (cx, cy), 9, color, -1)
                cv2.circle(img, (cx, cy), 11, (0, 0, 0), 1)

    def get_angle(self, p1, p2, p3):
        """Calculate angle at p2 between p1-p2-p3."""
        if len(self.lm_list) <= max(p1, p2, p3):
            return 0.0

        x1, y1 = self.lm_list[p1][1:]
        x2, y2 = self.lm_list[p2][1:]
        x3, y3 = self.lm_list[p3][1:]

        angle = math.degrees(
            math.atan2(y3 - y2, x3 - x2) -
            math.atan2(y1 - y2, x1 - x2)
        )
        angle = abs(angle)
        if angle > 180:
            angle = 360 - angle
        return angle


# ────────────────────────────────────────────────
# Exercise Analyzers
# ────────────────────────────────────────────────

# Exercise-specific angle thresholds (expandable)
EXERCISE_CONFIG = {
    'squat': {
        'cal_per_rep': 0.45,
        'hip_angle_range': [60, 175],       # bottom to top
        'phase_down_threshold': 30,         # % to trigger bottom
        'phase_up_threshold': 90,           # % to trigger top (count rep)
        'label': 'SQUAT',
    },
    'deadlift': {
        'cal_per_rep': 0.55,
        'hip_angle_range': [50, 170],
        'phase_down_threshold': 30,
        'phase_up_threshold': 90,
        'label': 'DEADLIFT',
    }
}


# ────────────────────────────────────────────────
# Flask App
# ────────────────────────────────────────────────

app = Flask(__name__)

front_camera = None
side_camera = None
front_lock = Lock()
side_lock = Lock()

# Session state
session_state = {
    'reps': 0,
    'phase': 0,       # 0 = top/start, 1 = bottom reached
    'kcal': 0.0,
    'exercise': 'squat',
    'start_time': None
}


# ────────────────────────────────────────────────
# Front Camera Handler
# ────────────────────────────────────────────────

class FrontViewCamera:
    def __init__(self, cam_index=0):
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Front camera (index {cam_index}) not available")

        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        self.detector = PoseDetector()
        self.frame_count = 0
        self.last_lm = []

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None

        frame = cv2.resize(frame, (640, 360))
        self.frame_count += 1

        # Run detection every other frame for performance
        if self.frame_count % 2 == 0:
            frame, detected = self.detector.process(frame, draw_skeleton=True)
            if detected:
                self.last_lm = self.detector.lm_list.copy()
        else:
            detected = len(self.last_lm) > 0
            if detected:
                self.detector.lm_list = self.last_lm
                self.detector.draw_skeleton(frame, self.last_lm)

        # Front view analysis: shoulder balance
        if detected and len(self.last_lm) > 24:
            lm = self.last_lm
            shoulder_diff = abs(lm[11][2] - lm[12][2])
            status = "Shoulders level" if shoulder_diff < 22 else f"Uneven shoulders ({shoulder_diff}px)"
            color = (100, 255, 100) if shoulder_diff < 22 else (100, 100, 255)
            cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(frame, "No pose detected", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)

        # Label
        exercise = EXERCISE_CONFIG.get(session_state['exercise'], EXERCISE_CONFIG['squat'])
        cv2.putText(frame, f"FRONT VIEW  |  {exercise['label']}", (20, 340),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpeg.tobytes() if ret else None

    def release(self):
        if self.cap:
            self.cap.release()


# ────────────────────────────────────────────────
# Side Camera Handler
# ────────────────────────────────────────────────

class SideViewCamera:
    def __init__(self, cam_index=1):
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Side camera (index {cam_index}) not available")

        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        self.detector = PoseDetector()
        self.frame_count = 0
        self.last_lm = []

    def get_frame(self):
        global session_state

        ret, frame = self.cap.read()
        if not ret:
            return None

        frame = cv2.resize(frame, (640, 360))
        self.frame_count += 1

        if self.frame_count % 2 == 0:
            frame, detected = self.detector.process(frame, draw_skeleton=True)
            if detected:
                self.last_lm = self.detector.lm_list.copy()
        else:
            detected = len(self.last_lm) > 0
            if detected:
                self.detector.lm_list = self.last_lm
                self.detector.draw_skeleton(frame, self.last_lm)

        exercise = EXERCISE_CONFIG.get(session_state['exercise'], EXERCISE_CONFIG['squat'])

        if detected and len(self.last_lm) > 28:
            lm = self.last_lm

            # Hip angle (right side: shoulder-hip-knee)
            hip_angle = self.detector.get_angle(12, 24, 26)

            # Progress percentage
            angle_range = exercise['hip_angle_range']
            per = np.interp(hip_angle, angle_range, [0, 100])
            per = np.clip(per, 0, 100)

            # Rep counting (phase-based)
            if per < exercise['phase_down_threshold'] and session_state['phase'] == 0:
                session_state['phase'] = 1  # bottom reached
            elif per > exercise['phase_up_threshold'] and session_state['phase'] == 1:
                session_state['reps'] += 1
                session_state['phase'] = 0
                session_state['kcal'] += exercise['cal_per_rep']

            # Camera alignment check
            knee_x = lm[26][1]
            ankle_x = lm[28][1]
            offset = abs(knee_x - ankle_x)
            align_ok = offset < 35

            # Overlays
            cv2.putText(frame, f"Reps: {session_state['reps']}", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 180), 3)

            cv2.putText(frame, f"~{session_state['kcal']:.1f} kcal", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)

            align_text = "Good side view" if align_ok else f"Align camera ({int(offset)} px)"
            align_color = (100, 255, 100) if align_ok else (100, 100, 255)
            cv2.putText(frame, align_text, (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, align_color, 2)

            cv2.putText(frame, f"Hip angle: {int(hip_angle)}", (20, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Progress bar
            bar_y = int(np.interp(per, [0, 100], [300, 50]))
            cv2.rectangle(frame, (590, 50), (620, 300), (60, 60, 60), 2)
            cv2.rectangle(frame, (590, bar_y), (620, 300), (100, 255, 100), -1)
            cv2.putText(frame, f"{int(per)}%", (585, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 100), 1)
        else:
            cv2.putText(frame, "No pose detected", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)

        cv2.putText(frame, f"SIDE VIEW  |  {exercise['label']}", (20, 340),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpeg.tobytes() if ret else None

    def release(self):
        if self.cap:
            self.cap.release()


# ────────────────────────────────────────────────
# Stream Generators
# ────────────────────────────────────────────────

def make_placeholder_frame(label, message):
    """Generate a placeholder JPEG frame when a camera is unavailable."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (20, 20, 20)

    # Border
    cv2.rectangle(frame, (10, 10), (630, 350), (50, 50, 50), 1)

    # Camera icon (simple circle + triangle)
    cv2.circle(frame, (320, 140), 40, (60, 60, 60), -1)
    cv2.circle(frame, (320, 140), 42, (80, 80, 80), 2)
    pts = np.array([[305, 125], [305, 155], [345, 140]], np.int32)
    cv2.fillPoly(frame, [pts], (80, 80, 80))

    # Label
    cv2.putText(frame, label, (220, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)

    # Message
    cv2.putText(frame, message, (160, 260),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1)

    ret, jpeg = cv2.imencode('.jpg', frame)
    return jpeg.tobytes() if ret else None


def generate_placeholder(label, message):
    """Yield a single placeholder frame as an MJPEG stream."""
    frame = make_placeholder_frame(label, message)
    if frame:
        # Send a single frame and keep the connection alive
        while True:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(1)  # No need to spam frames for a static image


def generate_front():
    global front_camera
    if front_camera is None:
        with front_lock:
            if front_camera is None:
                try:
                    front_camera = FrontViewCamera(cam_index=0)
                except RuntimeError as e:
                    print(f"[WARN] {e}")
                    yield from generate_placeholder(
                        "FRONT CAMERA",
                        "No webcam found at index 0"
                    )
                    return

    while True:
        frame = front_camera.get_frame()
        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            time.sleep(0.02)


def generate_side():
    global side_camera
    if side_camera is None:
        with side_lock:
            if side_camera is None:
                try:
                    side_camera = SideViewCamera(cam_index=1)
                except RuntimeError as e:
                    print(f"[WARN] {e}")
                    yield from generate_placeholder(
                        "SIDE CAMERA",
                        "No webcam found at index 1 - Connect a second camera"
                    )
                    return

    while True:
        frame = side_camera.get_frame()
        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            time.sleep(20)


# ────────────────────────────────────────────────
# Routes
# ────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/front')
def video_front():
    return Response(generate_front(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/side')
def video_side():
    return Response(generate_side(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/reset')
def reset_counter():
    global session_state
    session_state['reps'] = 0
    session_state['phase'] = 0
    session_state['kcal'] = 0.0
    session_state['start_time'] = time.time()
    return jsonify({'status': 'ok', 'message': 'Counters reset'})


@app.route('/stats')
def get_stats():
    """API endpoint for live stats (polled by frontend)."""
    elapsed = 0
    if session_state.get('start_time'):
        elapsed = int(time.time() - session_state['start_time'])

    return jsonify({
        'reps': session_state['reps'],
        'kcal': round(session_state['kcal'], 1),
        'exercise': session_state['exercise'],
        'elapsed': elapsed
    })


@app.route('/exercise/<name>')
def set_exercise(n):
    """Switch the active exercise."""
    if n in EXERCISE_CONFIG:
        session_state['exercise'] = n
        return jsonify({'status': 'ok', 'exercise': n})
    return jsonify({'status': 'error', 'message': f'Unknown exercise: {n}'}), 400


# ────────────────────────────────────────────────
# Cleanup
# ────────────────────────────────────────────────

@app.teardown_appcontext
def cleanup(exception=None):
    global front_camera, side_camera
    if front_camera is not None:
        front_camera.release()
        front_camera = None
    if side_camera is not None:
        side_camera.release()
        side_camera = None


# ────────────────────────────────────────────────
# Run
# ────────────────────────────────────────────────

if __name__ == '__main__':
    session_state['start_time'] = time.time()
    print("\n  ╔══════════════════════════════════════╗")
    print("  ║   POSEGUARD — AI Posture Coach       ║")
    print("  ║   http://localhost:5000               ║")
    print("  ╚══════════════════════════════════════╝\n")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
