
import cv2
import mediapipe as mp


# MediaPipe initialization
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def create_pose_detector():

    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def detect_pose(frame, pose):

    # BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect body landmarks
    results = pose.process(rgb_frame)

    return results


def draw_skeleton(frame, results):

    if results.pose_landmarks:

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )


def get_hip_center(results):

    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark

    left_hip = landmarks[23]
    right_hip = landmarks[24]

    # Check visibility of both hips
    if left_hip.visibility < 0.5 or right_hip.visibility < 0.5:
        return None

    # Calculate normalized hip center
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2

    return hip_x, hip_y
