"""Small webcam helpers shared by capture.py and webcam.py."""
import cv2

CAMERA_INDEX = 0     # if the wrong camera opens, try 1
MIRROR = True        # selfie-style view (your right hand appears on the right side)


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Close apps that use the camera "
                           "(Zoom, Teams, Camera) or set CAMERA_INDEX = 1 in camera.py.")
    return cap


def read_frame(cap):
    """Returns the next frame (mirrored if MIRROR is on), or None if the camera stopped."""
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.flip(frame, 1) if MIRROR else frame


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2):
    # Dark outline first so the text is readable on any background.
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)