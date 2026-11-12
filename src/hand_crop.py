
"""
How the crop is made:
  MediaPipe -> Detects the hand and estimates 21 landmarks.
  The code -> Calculates the bounding box using min/max X and Y & Adds 25% margin.
  OpenCV -> Extracts the square region from the original image and resizes it to 224 x 224.
  No hand detected?
   -> Normal image: skip.
   -> NO_SIGN: use the center square instead.
"""
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ---- Settings ----
CROP_SIZE = 224      
MARGIN = 0.25        # extra space around the hand
MIN_CONFIDENCE = 0.5


MODEL_PATH = Path("models/hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


@dataclass
class CropResult:
    image: object        # square BGR crop, or None when nothing could be cropped
    status: str          # "hand" | "center_fallback" | "no_hand"
    square: tuple        # (x1, y1, x2, y2) of the square used in the ORIGINAL picture, or None



def square_from_box(box, margin, width, height):
    """Box (x1, y1, x2, y2) in pixels -> square with margin, kept inside the picture.
    Returns integer (x1, y1, x2, y2) with x2 - x1 == y2 - y1."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = max(1.0, min(side, width, height))          # cannot be bigger than the picture
    left = min(max(cx - side / 2, 0), width - side)    # slide the square back inside
    top = min(max(cy - side / 2, 0), height - side)
    s = int(side)                                      # floor everything: stays inside, stays square
    left, top = int(left), int(top)
    return left, top, left + s, top + s


def center_square(width, height):
    """Largest centred square (used for NO_SIGN images where no hand is found)."""
    s = min(width, height)
    left, top = (width - s) // 2, (height - s) // 2
    return left, top, left + s, top + s


def cut_and_resize(img, square, size):
    x1, y1, x2, y2 = square
    patch = img[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if patch.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(patch, (size, size), interpolation=interp)



# Hand detection (MediaPipe)
def _ensure_model():
    if not MODEL_PATH.exists():
        print(f"Downloading the MediaPipe hand model to {MODEL_PATH} (one time)...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH.read_bytes()


class HandDetector:
    """Finds the hand box. Works with new MediaPipe (tasks)."""

    def __init__(self, min_confidence=MIN_CONFIDENCE):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=_ensure_model()),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect_box(self, bgr):
        """Returns (x1, y1, x2, y2) in pixels around the landmarks of the best hand, or None."""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        hands = []                                    # list of (score, [(x, y), ...] normalised)

        image = vision_image = None
        import mediapipe as mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        res = self._landmarker.detect(image)

        for lm, hd in zip(res.hand_landmarks, res.handedness):
            hands.append((hd[0].score, [(p.x, p.y) for p in lm]))

        if not hands:
            return None

        _, pts = max(hands, key=lambda t: t[0])
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h


class HandCropper:
    def __init__(self, size=CROP_SIZE, margin=MARGIN, min_confidence=MIN_CONFIDENCE, detector=None):
        self.size, self.margin = size, margin
        self.detector = detector or HandDetector(min_confidence)

    def crop(self, bgr, fallback_center=False):
        """when no hand is found, use the centre square instead.
        (used for NO_SIGN images, where 'no hand' is a normal situation)."""
        h, w = bgr.shape[:2]
        box = self.detector.detect_box(bgr)
        if box is not None:
            square, status = square_from_box(box, self.margin, w, h), "hand"
        elif fallback_center:
            square, status = center_square(w, h), "center_fallback"
        else:
            return CropResult(None, "no_hand", None)
        return CropResult(cut_and_resize(bgr, square, self.size), status, square)

    def resize_only(self, bgr):
        """No detection: centre square, resized. For images that are ALREADY a hand crop."""
        h, w = bgr.shape[:2]
        square = center_square(w, h)
        return CropResult(cut_and_resize(bgr, square, self.size), "resized_only", square)


def read_image(path):
    return cv2.imread(str(path))


def write_image(path, img, quality=95):
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    buf.tofile(str(path))
