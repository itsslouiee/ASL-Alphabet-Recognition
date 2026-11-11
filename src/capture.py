"""
Record your own ASL photos for training and testing.

Run from the project root:
    python src/capture.py --setup grey_bright

One session = one condition (one background + one lighting). The session name becomes a folder:
    mydata/<setup>/<CLASS>/<CLASS>_<timestamp>.jpg

Keys:
    A-Y   start recording that letter (press the same key again to stop). J and Z are not recorded.
          If that letter is already complete (50 photos), it asks "Re-record it? y / n".
          y = its old photos are moved to _trash and recording starts again; n = nothing changes.
    0     record NO_SIGN (hand visible but not signing a letter, hand moving, or empty view)
    Backspace (or -)   redo: moves the photos of the current/last class to _trash and resets it to 0
    ESC   quit

Each class stops by itself at TARGET_PER_CLASS photos (50). Run the script again with the same
--setup to continue where you stopped (a letter with fewer than 50 photos just continues). Counts come from the files on disk, so if you delete a few
bad photos by hand, pressing that letter again records only the missing ones.
Nothing is ever overwritten, and "redo" moves photos to mydata/<setup>/_trash/ (not deleted).

These photos are only a STAGING area (mydata). They go into dataset/ later, after you
have looked at them and removed the bad ones.

IMPORTANT:
  - The photos are the FULL webcam frame, not a cropped box. The hand is cropped later with
    MediaPipe, the same way for every dataset.
  - The photos are saved NOT mirrored. Only the preview on screen is mirrored (like a mirror),
    because a mirrored photo of your right hand looks like a left hand.
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2

import camera

# ---- Settings ----
TARGET_PER_CLASS = 50   # photos per class per session
SAVE_EVERY = 0.4        # seconds between photos (move your hand a little between them)
GET_READY = 3.0         # seconds to get your hand ready after pressing a key
JPEG_QUALITY = 95

LETTERS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in "JZ"]   # 24 letters
CLASSES = LETTERS + ["NO_SIGN"]

KEY_TO_CLASS = {}
for letter in LETTERS:
    KEY_TO_CLASS[ord(letter)] = letter
    KEY_TO_CLASS[ord(letter.lower())] = letter
KEY_TO_CLASS[ord("0")] = "NO_SIGN"
MOVING_KEYS = {ord(k) for k in "jJzZ"}   # these letters need movement


def count_images(folder):
    return len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0


def move_to_trash(out_root, name):
    """Move this class's photos (this session) into _trash/. Returns how many were moved."""
    folder = out_root / name
    files = list(folder.glob("*.jpg")) if folder.is_dir() else []
    if not files:
        return 0
    trash = out_root / "_trash" / f"{name}_{int(time.time())}"
    trash.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.move(str(f), str(trash / f.name))
    return len(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", required=True, help="name of this condition, e.g. grey_bright")
    args = parser.parse_args()

    out_root = Path("mydata") / args.setup
    counts = {name: count_images(out_root / name) for name in CLASSES}

    cap = camera.open_camera()
    current = None
    last_class = None
    confirm = None          # a letter waiting for "re-record? y/n"
    start_at = 0.0
    last_saved = 0.0
    message, message_until = "", 0.0

    while True:
        ok, frame = cap.read()          # raw frame, NOT mirrored: this is what gets saved
        if not ok:
            break
        now = time.time()

        # --- save a photo ---
        if current and now >= start_at and now - last_saved >= SAVE_EVERY:
            folder = out_root / current
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{current}_{int(now * 1000)}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            counts[current] += 1
            last_saved = now
            if counts[current] >= TARGET_PER_CLASS:
                message, message_until = f"{current} is done!", now + 2
                current = None

        # --- draw the preview (mirrored, like a mirror) ---
        view = cv2.flip(frame, 1) if camera.MIRROR else frame.copy()
        done = sum(c >= TARGET_PER_CLASS for c in counts.values())
        camera.draw_text(view, f"setup: {args.setup}   done: {done}/{len(CLASSES)}", (20, 30))
        if confirm:
            camera.draw_text(view, f"{confirm} already has {counts[confirm]} photos. Re-record it?",
                             (20, 80), scale=0.8, color=(0, 255, 255), thickness=2)
            camera.draw_text(view, "y = yes (old photos go to _trash)   n = no", (20, 115),
                             scale=0.7, color=(0, 255, 255))
        elif current and now < start_at:
            camera.draw_text(view, f"{current}: get ready... {start_at - now:.0f}", (20, 80),
                             scale=1.2, color=(0, 255, 255), thickness=3)
        elif current:
            camera.draw_text(view, f"RECORDING {current}: {counts[current]}/{TARGET_PER_CLASS}",
                             (20, 80), scale=1.2, color=(0, 0, 255), thickness=3)
        else:
            camera.draw_text(view, "press a letter key (0 = NO_SIGN)", (20, 80), scale=0.9)
            camera.draw_text(view, "Backspace = redo last class | ESC = quit", (20, 110), scale=0.6)
        if now < message_until:
            camera.draw_text(view, message, (20, 150), scale=0.8, color=(0, 255, 0))
        cv2.imshow("ASL capture", view)

        # --- keys ---
        key = cv2.waitKey(1) & 0xFF
        if confirm:                                         # waiting for yes / no
            if key in (ord("y"), ord("Y")):
                moved = move_to_trash(out_root, confirm)
                counts[confirm] = 0
                current = last_class = confirm
                start_at = now + GET_READY
                message, message_until = f"{confirm}: {moved} old photos moved to _trash", now + 3
                confirm = None
            elif key in (ord("n"), ord("N"), 27):
                confirm = None
            continue                                        # ignore every other key
        if key == 27:
            break
        if key in (8, 127, ord("-")):                      # redo
            target = current or last_class
            if target is None:
                message, message_until = "nothing to redo yet", now + 2
            else:
                moved = move_to_trash(out_root, target)
                counts[target] = 0
                current = None
                message, message_until = f"{target}: {moved} photos moved to _trash, record it again", now + 3
        elif key in MOVING_KEYS:
            message, message_until = "J and Z need movement: not recorded", now + 2
        elif key in KEY_TO_CLASS:
            chosen = KEY_TO_CLASS[key]
            if chosen == current:
                current = None
            elif counts[chosen] >= TARGET_PER_CLASS:
                current = None                              # pause, then ask
                confirm = chosen
            else:
                current = last_class = chosen
                start_at = now + GET_READY

    cap.release()
    cv2.destroyAllWindows()
    todo = [f"{n} {counts[n]}/{TARGET_PER_CLASS}" for n in CLASSES if counts[n] < TARGET_PER_CLASS]
    print(f"\nSession '{args.setup}': " + ("all classes complete." if not todo else "not finished yet:"))
    if todo:
        print("  " + ", ".join(todo))


if __name__ == "__main__":
    main()