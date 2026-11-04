"""
Small webcam helpers shared by capture.py and webcam.py.
Both scripts use the SAME box position, size and mirroring, so the photos you record
look exactly like the frames the model sees in the live demo.
"""
import cv2

CAMERA_INDEX = 0     # if the wrong camera opens, try 1
BOX_FRACTION = 0.62  # side of the hand box as a fraction of the frame height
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


def hand_box(frame):
    """The hand box, on the LEFT side of the picture: (x1, y1, x2, y2).
    Sized relative to the frame so it looks the same on any camera resolution."""
    h, w = frame.shape[:2]
    size = int(h * BOX_FRACTION)
    x1 = int(w * 0.05)
    y1 = int(h * 0.075)
    return x1, y1, x1 + size, y1 + size


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2):
    # Dark outline first so the text is readable on any background.
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
