"""
Live webcam demo for the MobileNet ASL model.

Hold your hand inside the box on the left. The big letter on the right is the answer.
Hold a sign still for a moment and the ring fills up: the letter is added to the word at the bottom.
The three most likely letters (with percentages) are shown small at the very bottom.

Keys:  space = add a space | backspace = delete | c = clear the word
       p = show/hide what the model sees | m = mirror the view | q or ESC = quit

Needs in the same folder: webcam.py, camera.py, data_loader.py, model.py, mobilenet_asl.pth
Run from that folder:  python webcam.py
Tip: put any .ttf font file named font.ttf next to this script to change the font.
"""
import time
from collections import deque
from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import camera
from data_loader import build_transforms, IMAGENET_MEAN, IMAGENET_STD
from model import build_mobilenet

# --- THE ONLY CHANGE: 26 classes instead of 29 ---
CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

# ---- Settings ----
MODEL_PATH = "mobilenet_asl.pth"
SMOOTH_FRAMES = 15        # INCREASED: Average over more frames so it doesn't flicker
MIN_CONFIDENCE = 0.30     # DECREASED: Accept 30% confidence instead of 50%
HOLD_SECONDS = 2.0        # INCREASED: Hold the sign for 2 seconds to lock it in
WINDOW_NAME = "ASL"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Look (RGB colors) ----
PINK = (255, 143, 177)
LAVENDER = (190, 165, 255)
MINT = (140, 222, 190)
PLUM = (86, 58, 99)           # main text color
SOFT = (160, 135, 180)        # quieter text
FONT_FILES = ["font.ttf", "ARLRDBD.TTF", "Arial Rounded Bold.ttf",
              "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]

# val_tf = resize, center crop to 128x128, ImageNet normalization (same as validation)
_, val_tf = build_transforms()


# =====================================================================
# Model part
# =====================================================================
def load_model(path=MODEL_PATH):
    model = build_mobilenet(num_classes=len(CLASSES), pretrained=False)   # no download needed
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.to(DEVICE).eval()     # eval(): dropout off, BatchNorm uses learned statistics


def predict(model, roi_bgr):
    """Takes the cropped hand box (OpenCV gives BGR), returns probabilities for every class."""
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)         # the model was trained on RGB
    tensor = val_tf(Image.fromarray(rgb))
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(DEVICE))
        probs = torch.softmax(logits, dim=1)[0]            # scores -> probabilities summing to 1
    return probs.cpu().numpy(), tensor


def tensor_to_preview(tensor):
    """Undo the normalization so you can SEE what the model sees (returns an RGB image)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


# =====================================================================
# Drawing part (colors, cards, text)
# =====================================================================
@lru_cache(maxsize=None)
def get_font(size):
    for name in FONT_FILES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                      # very old Pillow
        return ImageFont.load_default()


def text_at(d, xy, text, font, fill, anchor="mm"):
    """Draw text centered ('mm') or left-aligned ('lm') on xy."""
    try:
        d.text(xy, text, font=font, fill=fill, anchor=anchor)
    except (ValueError, TypeError):        # basic bitmap font cannot use anchors
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        x = xy[0] - (r - l) / 2 if anchor == "mm" else xy[0]
        d.text((x, xy[1] - (b - t) / 2), text, font=font, fill=fill)


def draw_ui(frame_bgr, box, label, top3, progress, locked, word, preview, flash, now):
    """Returns a new picture: the camera frame with the cute interface on top."""
    H, W = frame_bgr.shape[:2]
    k = H / 480                            # scale everything with the camera resolution
    x1, y1, x2, y2 = box
    m = int(20 * k)

    # --- layout ---
    card = (x2 + m, y1, W - m, y2)                                   # big letter card
    bar_top = y2 + int(18 * k)
    word_bar = (m, bar_top, W - m, bar_top + int(52 * k))            # the word being spelled
    chip_top = word_bar[3] + int(10 * k)
    chip_h, gap = int(36 * k), int(10 * k)
    chip_w = (W - 2 * m - 2 * gap) // 3                              # three chips, bottom row
    hint_font = get_font(max(10, int(12 * k)))
    hint = "space  |  backspace  |  c clear  |  p preview  |  m mirror  |  q quit"

    base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def panel(rect, radius, alpha=205):
        a, b, c, e = rect
        d.rounded_rectangle((a, b + 4 * k, c, e + 4 * k), radius, fill=(70, 40, 90, 45))  # soft shadow
        d.rounded_rectangle(rect, radius, fill=(255, 255, 255, alpha))

    # --- translucent cards (drawn on a separate layer, then blended onto the camera picture) ---
    hint_w = d.textlength(hint, font=hint_font) + 24 * k
    hint_rect = (W - m - hint_w, int(5 * k), W - m, int(5 * k) + int(22 * k))
    d.rounded_rectangle(hint_rect, int(11 * k), fill=(255, 255, 255, 170))
    panel(card, int(28 * k))
    panel(word_bar, int(26 * k))
    for i, (_, p) in enumerate(top3):
        x0 = m + i * (chip_w + gap)
        panel((x0, chip_top, x0 + chip_w, chip_top + chip_h), chip_h // 2, alpha=190)
        if p >= 0.02:                                                  # pastel fill = how sure
            fill_w = min(chip_w, max(chip_h, int(chip_w * p)))
            d.rounded_rectangle((x0, chip_top, x0 + fill_w, chip_top + chip_h), chip_h // 2,
                                fill=(PINK if i == 0 else LAVENDER) + (235,))

    out = Image.alpha_composite(base, layer).convert("RGB")
    d2 = ImageDraw.Draw(out)                                         # opaque things and text

    # --- hint line ---
    text_at(d2, (hint_rect[0] + 12 * k, (hint_rect[1] + hint_rect[3]) / 2), hint, hint_font, SOFT, "lm")

    # --- hand box border: lavender = waiting, pink = I see something, mint = just added ---
    border = MINT if flash else (PINK if label != "?" else LAVENDER)
    d2.rounded_rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), int(24 * k), outline=border,
                         width=max(3, int(5 * k)))

    # --- big letter with a progress ring ---
    cx = (card[0] + card[2]) // 2
    cy = (card[1] + card[3]) // 2 + int(8 * k)
    D = int(min(card[2] - card[0], card[3] - card[1]) * 0.70)
    ring = (cx - D // 2, cy - D // 2, cx + D // 2, cy + D // 2)
    rw = max(8, int(12 * k))
    d2.ellipse(ring, outline=(240, 228, 248), width=rw)
    shown = 1.0 if locked else progress
    if shown > 0:
        d2.arc(ring, -90, -90 + 360 * shown, fill=MINT if locked else PINK, width=rw)
    text_at(d2, (cx, cy), label, get_font(int(D * 0.55)), PLUM if label != "?" else (205, 185, 220))
    text_at(d2, (cx, card[1] + 28 * k), "i think it's", get_font(int(18 * k)), SOFT)
    if label == "?":
        caption = "show me a sign"
    elif locked:
        caption = "added!"
    elif progress > 0:
        caption = "hold still..."
    else:
        caption = "hold it to add"
    text_at(d2, (cx, card[3] - 26 * k), caption, get_font(int(18 * k)), SOFT)

    # --- word bar ---
    wfont = get_font(int(26 * k))
    pad = int(20 * k)
    ymid = (word_bar[1] + word_bar[3]) / 2
    if word:
        shown_word = word + ("_" if int(now * 2) % 2 == 0 else " ")
        while d2.textlength(shown_word, font=wfont) > (word_bar[2] - word_bar[0] - 2 * pad) \
                and len(shown_word) > 1:
            shown_word = shown_word[1:]                                # keep the end of long words
        text_at(d2, (word_bar[0] + pad, ymid), shown_word, wfont, PLUM, "lm")
    else:
        text_at(d2, (word_bar[0] + pad, ymid), "hold a sign to spell a word...", wfont, (205, 190, 220), "lm")

    # --- top-3 chips (small, at the bottom) ---
    cfont = get_font(int(17 * k))
    for i, (name, p) in enumerate(top3):
        x0 = m + i * (chip_w + gap)
        text_at(d2, (x0 + chip_w / 2, chip_top + chip_h / 2), f"{name}   {int(round(p * 100))}%", cfont, PLUM)

    # --- optional: what the model sees ---
    if preview is not None:
        ps = int(64 * k)
        px, py = W - m - ps - int(8 * k), y1 + int(8 * k)
        out.paste(preview.resize((ps, ps), Image.NEAREST), (px, py))
        d2.rounded_rectangle((px - 2, py - 2, px + ps + 2, py + ps + 2), int(8 * k), outline=LAVENDER, width=3)

    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


# =====================================================================
# Main loop
# =====================================================================
def main():
    model = load_model()
    cap = camera.open_camera()
    recent = deque(maxlen=SMOOTH_FRAMES)

    word = ""
    show_preview = False
    stable = None           # the letter currently being held
    since = 0.0             # when we started holding it
    locked = False          # True right after the letter was added (must change sign to add again)
    flash_until = 0.0

    while True:
        frame = camera.read_frame(cap)
        if frame is None:
            print("Lost the camera feed.")
            break

        box = camera.hand_box(frame)
        x1, y1, x2, y2 = box
        probs, tensor = predict(model, frame[y1:y2, x1:x2])   # predict BEFORE drawing anything
        recent.append(probs)
        avg = np.mean(recent, axis=0)
        order = np.argsort(avg)[::-1][:3]
        label = CLASSES[order[0]] if avg[order[0]] >= MIN_CONFIDENCE else "?"
        top3 = [(CLASSES[i], float(avg[i])) for i in order]

        # --- hold-to-add logic ---
        now = time.time()
        progress = 0.0
        if label == "?":
            stable, locked = None, False
        elif label != stable:
            # If it changes to a new letter, reset. But if we were already holding something, 
            # give it a tiny grace period before resetting the progress bar to zero.
            stable, since, locked = label, now, False
        else:
            progress = min((now - since) / HOLD_SECONDS, 1.0)
            if progress >= 1.0 and not locked:
                word += label
                locked = True
                flash_until = now + 0.6

        preview = tensor_to_preview(tensor) if show_preview else None
        canvas = draw_ui(frame, box, label, top3, progress, locked, word, preview,
                         now < flash_until, now)
        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            camera.MIRROR = not camera.MIRROR
            recent.clear()
        elif key == ord("p"):
            show_preview = not show_preview
        elif key == ord("c"):
            word = ""
        elif key == 32:                       # space bar
            word += " "
        elif key in (8, 127):                 # backspace (Windows / Mac)
            word = word[:-1]

    cap.release()
    cv2.destroyAllWindows()
    if word.strip():
        print(f"You spelled: {word}")


if __name__ == "__main__":
    main()