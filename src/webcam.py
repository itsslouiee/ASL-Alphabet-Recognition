"""Live ASL demo. Run from the project root:  python src/webcam.py   (q to quit)"""
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import torch
from PIL import Image
from torchvision import transforms

import camera
from data_loader import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from model import build_mobilenet

# ---- Configuration ----
ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = ROOT / "models" / "mobilenet_asl.pth"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
SHOW_CROP = False        # True = also open the separate "Hand Crop" window
WINDOW_SECONDS = 1.0     # voting: how far back to look
MIN_AGREEMENT = 0.6      # voting: the winning letter must be at least 60% of the window

YELLOW, GREEN = (0, 255, 255), (0, 255, 0)

# ---- Load model ----
model = build_mobilenet(num_classes=len(CLASSES), pretrained=False)
checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
if "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ---- MediaPipe hand detection ----
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

history = deque()        # (time, label) for the voting window


def crop_hand(frame, landmarks):
    h, w = frame.shape[:2]

    xs = [int(lm.x * w) for lm in landmarks]
    ys = [int(lm.y * h) for lm in landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    side = int(max(x_max - x_min, y_max - y_min) * 1.25)
    side = min(side, w, h)

    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    x1 = max(0, min(cx - side // 2, w - side))
    y1 = max(0, min(cy - side // 2, h - side))

    crop = frame[y1:y1 + side, x1:x1 + side]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (224, 224))


def hand_area(hand):
    return ((max(lm.x for lm in hand) - min(lm.x for lm in hand)) *
            (max(lm.y for lm in hand) - min(lm.y for lm in hand)))


def vote(label, now):
    """Most frequent letter in the last WINDOW_SECONDS, or None if there is no clear winner."""
    history.append((now, label))
    while history and now - history[0][0] > WINDOW_SECONDS:
        history.popleft()

    best, n = Counter(l for _, l in history).most_common(1)[0]
    return best if n / len(history) >= MIN_AGREEMENT else None


def main():
    cap = camera.open_camera()

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            frame = camera.read_frame(cap)          # mirrored, same as the old version
            if frame is None:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = int(time.monotonic() * 1000)   # always increasing
            result = landmarker.detect_for_video(mp_image, timestamp)

            prediction, confidence = "NO_SIGN", 0.0
            hand_found = False

            if result.hand_landmarks:
                landmarks = max(result.hand_landmarks, key=hand_area)   # largest hand
                hand_crop = crop_hand(frame, landmarks)

                if hand_crop is not None:
                    hand_found = True
                    image = Image.fromarray(cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB))
                    x = transform(image).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():
                        probs = torch.softmax(model(x), dim=1)
                        conf, idx = probs.max(dim=1)

                    prediction, confidence = CLASSES[idx.item()], conf.item()
                    if SHOW_CROP:
                        cv2.imshow("Hand Crop", hand_crop)

            # line 1: live prediction, every frame
            live = f"live: {prediction} ({confidence:.0%})" if hand_found else "live: no hand"
            camera.draw_text(frame, live, (20, 40), scale=0.8, color=YELLOW)

            # line 2: vote over the last WINDOW_SECONDS
            voted = vote(prediction, time.monotonic())
            text = f"I predict: {voted}" if voted else "I predict: ..."
            camera.draw_text(frame, text, (20, 90), scale=1.2, color=GREEN, thickness=3)

            cv2.imshow("ASL Webcam Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()