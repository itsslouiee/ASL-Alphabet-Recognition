import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import get_dataloaders
from model import build_mobilenet
from report import build_report
from train import DEVICE

OUT_DIR = Path("eval_results")
TOP_PAIRS = 10
MODEL_PATH = Path("models/mobilenet_asl.pth")


def evaluate():
    OUT_DIR.mkdir(exist_ok=True)

    _, _, test_loader, classes = get_dataloaders()
    labels = list(range(len(classes)))

    model = build_mobilenet(num_classes=len(classes), pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, targets in test_loader:
            preds = model(images.to(DEVICE)).argmax(dim=1).cpu()
            y_true += targets.tolist()
            y_pred += preds.tolist()

    # test_loader has shuffle=False, so the order matches samples
    samples = test_loader.dataset.samples
    participants = [Path(p).stem.split("_")[0] for p, _ in samples]

    # Figures: results_summary.png + confusion_matrix_clean.png
    build_report(y_true, y_pred, participants, classes, OUT_DIR,
                 title="ASL fingerspelling recognizer: results on unseen signers",
                 note="Test signers were never used for training or validation. "
                      "Each image is judged on its own (no smoothing).")

    # Text report: classification report + per-class error rate
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100, row_sums, out=np.zeros(cm.shape), where=row_sums > 0)

    report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                   digits=3, zero_division=0)
    error_rate = 100 - cm_pct.diagonal()
    error_lines = [f"{classes[i]:8s} {error_rate[i]:6.2f}%" for i in np.argsort(-error_rate)]

    accuracy = 100 * np.mean(np.array(y_true) == np.array(y_pred))
    text = (f"Test accuracy: {accuracy:.2f}% ({len(y_true)} images)\n\n{report}\n"
            f"Error rate per class (1 - recall), highest first:\n" + "\n".join(error_lines))
    (OUT_DIR / "classification_report.txt").write_text(text)

    # Most confused pairs (actual -> predicted)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], i, j) for i in labels for j in labels if off[i, j] > 0),
                   reverse=True)[:TOP_PAIRS]

    # Misclassified images
    with open(OUT_DIR / "misclassified.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "participant", "actual", "predicted"])
        for (path, _), who, t, p in zip(samples, participants, y_true, y_pred):
            if t != p:
                writer.writerow([path, who, classes[t], classes[p]])

    print(text)
    print(f"\nTop {len(pairs)} confused pairs (actual -> predicted):")
    for count, i, j in pairs:
        print(f"  {classes[i]} -> {classes[j]}: {count}")
    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    evaluate()