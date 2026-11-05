"""
Record your own hand photos for training.

Run on your own PC (not Colab):
    python capture.py --setup room1        # one folder per session: room1, room2, ..., holdout

Keys:
    a-z  start recording that letter (press the same key again to stop)
    0 = nothing (empty box)    1 = del    2 = space
    ESC  quit

Photos are saved to data/my_data/<setup>/<letter>/ while you hold your hand in the green box.
Move your hand a little while recording (tilt, shift, change distance), so the photos
are not all identical. Recording stops by itself at TARGET_PER_CLASS photos per letter.
"""
import argparse
import time
from pathlib import Path
import cv2

import camera

# ---- Settings ----
TARGET_PER_CLASS = 150    # photos per letter
SAVE_EVERY = 0.2          # 5 photos per second
GET_READY = 2.0           # seconds to get ready
SAVE_SIZE = 160           # 160x160 photos

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
KEY_TO_CLASS = {ord(letter): letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
KEY_TO_CLASS.update({ord(letter.lower()): letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})

def count_images(folder):
    return len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0

def get_static_box(frame):
    """Creates a fixed square box in the center-left of the screen."""
    h, w = frame.shape[:2]
    size = int(h * 0.6) # Box is 60% of the screen height
    x1 = int(w * 0.1)
    y1 = int(h * 0.2)
    return x1, y1, x1 + size, y1 + size

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", default="my_room", help="name of this recording session")
    args = parser.parse_args()

    # Saves to data/my_data/my_room/A, data/my_data/my_room/B, etc.
    out_root = Path("data/my_data") / args.setup
    counts = {name: count_images(out_root / name) for name in CLASSES}

    cap = camera.open_camera()
    current = None        
    start_at = 0.0
    last_saved = 0.0
    message = ""
    message_until = 0.0

    while True:
        frame = camera.read_frame(cap)
        if frame is None: break

        x1, y1, x2, y2 = get_static_box(frame)
        roi = frame[y1:y2, x1:x2].copy()       
        now = time.time()

        # --- save a photo ---
        if current and now >= start_at and now - last_saved >= SAVE_EVERY:
            folder = out_root / current
            folder.mkdir(parents=True, exist_ok=True)
            small = cv2.resize(roi, (SAVE_SIZE, SAVE_SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / f"{current}_{int(now * 1000)}.jpg"), small)
            counts[current] += 1
            last_saved = now
            if counts[current] >= TARGET_PER_CLASS:
                message, message_until = f"{current} is done!", now + 2
                current = None

        # --- draw the screen ---
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if current and now < start_at:
            camera.draw_text(frame, f"{current}: get ready... {start_at - now:.0f}", (20, 80), scale=1.2, color=(0, 255, 255), thickness=3)
        elif current:
            camera.draw_text(frame, f"RECORDING {current}: {counts[current]}/{TARGET_PER_CLASS}", (20, 80), scale=1.2, color=(0, 0, 255), thickness=3)
        else:
            camera.draw_text(frame, "press a letter key to start", (20, 80), scale=0.9)
            
        camera.draw_text(frame, f"setup: {args.setup}", (20, 30))
        
        cv2.imshow("ASL capture", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        if key in KEY_TO_CLASS:
            chosen = KEY_TO_CLASS[key]
            if chosen == current: 
                current = None
            elif counts[chosen] >= TARGET_PER_CLASS:
                message, message_until = f"{chosen} already done", now + 2
            else:
                current = chosen
                start_at = now + GET_READY

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()