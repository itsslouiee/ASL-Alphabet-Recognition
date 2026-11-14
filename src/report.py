"""
y_true / y_pred : class indices (same order as `classes`)
participants    : one signer id per test image, e.g. "P6"
Writes two PNGs into out_dir:
    results_summary.png        headline numbers, per-letter accuracy, most common mistakes
    confusion_matrix.png only the letters that actually get confused, in percent
"""
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Patch

# ---- palette (blue = fine, orange = needs attention; text always in ink colors) ----
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
EMPTY_CELL = "#f1f0ec"

GOOD_AT = 0.95          # a letter counts as "recognized well" at or above this
MIN_SIGNER_IMAGES = 100  # signers with fewer images are not shown as a headline tile


# --------------------------------------------------------------------------- numbers
def summarize(y_true, y_pred, participants, classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    who = np.asarray(participants)
    n = len(classes)

    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.full(n, np.nan), where=support > 0)

    wrong = y_true != y_pred
    signers = {}
    for s in sorted(set(who)):
        m = who == s
        signers[s] = {"n": int(m.sum()), "errors": int((wrong & m).sum())}
        signers[s]["acc"] = 1 - signers[s]["errors"] / signers[s]["n"]

    pair_signers = defaultdict(Counter)
    for t, p, s in zip(y_true[wrong], y_pred[wrong], who[wrong]):
        pair_signers[(int(t), int(p))][s] += 1

    return {
        "cm": cm, "support": support, "recall": recall, "signers": signers,
        "pair_signers": pair_signers, "total": len(y_true),
        "errors": int(wrong.sum()), "accuracy": 1 - wrong.mean(),
    }


# --------------------------------------------------------------------------- figure 1
def _tile(bg, x, y, w, h, value, label, sub, accent):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006",
                                fc="white", ec=GRID, lw=1.2, transform=bg.transData))
    bg.add_patch(FancyBboxPatch((x, y), 0.006, h, boxstyle="square,pad=0",
                                fc=accent, ec="none", transform=bg.transData))
    bg.text(x + 0.02, y + h * 0.60, value, fontsize=27, color=INK, va="center", weight="bold")
    bg.text(x + 0.02, y + h * 0.27, label, fontsize=11.5, color=INK, va="center")
    bg.text(x + 0.02, y + h * 0.10, sub, fontsize=9.5, color=MUTED, va="center")


def _fmt_pct(r):
    p = r * 100
    return f"{p:.1f}%" if (p < 100 and round(p) == 100) else f"{p:.0f}%"


def _signer_text(counter):
    total = sum(counter.values())
    names = [s for s, c in counter.most_common() if c / total >= 0.1]
    return " + ".join(names)


def plot_summary(S, classes, path, title, note=None):
    cm, support, recall = S["cm"], S["support"], S["recall"]
    signers = S["signers"]
    present = [i for i in range(len(classes)) if support[i] > 0]

    fig = plt.figure(figsize=(16, 10), dpi=150, facecolor=SURFACE)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1), bg.set_ylim(0, 1), bg.axis("off")

    # ---- title
    bg.text(0.05, 0.955, title, fontsize=22, color=INK, weight="bold", va="center")
    sub = (f"{S['total']:,} test images  ·  {len(present)} classes (letters + NO_SIGN)")
    bg.text(0.05, 0.917, sub, fontsize=12, color=INK2, va="center")

    # ---- headline tiles
    good = [i for i in present if recall[i] >= GOOD_AT]
    big = {s: d for s, d in signers.items() if d["n"] >= MIN_SIGNER_IMAGES}
    tiles = [(f"{S['accuracy']:.1%}", "Overall test accuracy", f"{S['total']:,} images",
              BLUE if S["accuracy"] >= 0.9 else ORANGE)]
    if len(big) >= 2:
        ranked = sorted(big.items(), key=lambda kv: kv[1]["acc"])
        for (s, d), tag in ((ranked[-1], "best signer"), (ranked[0], "weakest signer")):
            tiles.append((f"{d['acc']:.1%}", f"Signer {s}", f"{tag}  ·  {d['n']:,} images",
                          BLUE if d["acc"] >= 0.9 else ORANGE))
    tiles.append((f"{len(good)} of {len(present)}", f"classes correct ≥ {GOOD_AT:.0%} of the time",
                  "per-class accuracy, see below", BLUE))

    k, gap, left, right = len(tiles), 0.015, 0.05, 0.95
    w = (right - left - gap * (k - 1)) / k
    for j, t in enumerate(tiles):
        _tile(bg, left + j * (w + gap), 0.752, w, 0.128, *t)

    # ---- left: per-letter accuracy
    ax = fig.add_axes([0.105, 0.115, 0.355, 0.525], facecolor=SURFACE)
    order = sorted(present, key=lambda i: recall[i])            # worst first (stable)
    vals = [recall[i] * 100 for i in order]
    ax.barh(range(len(order)), vals, height=0.62,
            color=[ORANGE if recall[i] < GOOD_AT else BLUE for i in order])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([classes[i] for i in order], fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10, color=MUTED)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="y", pad=6)
    for y, i in enumerate(order):
        if recall[i] < 1:
            ax.text(recall[i] * 100 + 1.4, y, _fmt_pct(recall[i]), va="center",
                    fontsize=10, color=INK)

    bg.text(0.05, 0.712, "How often each letter is recognized correctly", fontsize=14,
            color=INK, weight="bold", va="center")
    bg.text(0.05, 0.689, "Share of that letter's test images the model got right  ·  "
            "bars without a number are 100%", fontsize=10, color=MUTED, va="center")
    fig.legend(handles=[Patch(color=BLUE, label=f"{GOOD_AT:.0%} or higher"),
                        Patch(color=ORANGE, label=f"below {GOOD_AT:.0%}")],
               loc="center left", bbox_to_anchor=(0.045, 0.662), ncol=2, frameon=False,
               fontsize=10, labelcolor=INK2, handlelength=1.1, columnspacing=1.5)

    # ---- right top: most common mistakes
    pairs = Counter({p: sum(c.values()) for p, c in S["pair_signers"].items()})
    top = pairs.most_common(8)
    ax2 = fig.add_axes([0.60, 0.385, 0.355, 0.255], facecolor=SURFACE)
    if top:
        cnt = [c for _, c in top]
        ax2.barh(range(len(top)), cnt, height=0.58, color=ORANGE)
        ax2.set_yticks(range(len(top)))
        ax2.set_yticklabels([f"{classes[t]}  →  {classes[p]}" for (t, p), _ in top],
                            fontsize=11, color=INK)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(cnt) * 1.62)
        for y, ((t, p), c) in enumerate(top):
            ax2.text(c + max(cnt) * 0.02, y,
                     f"{c} of {S['support'][t]}  ·  {_signer_text(S['pair_signers'][(t, p)])}",
                     va="center", fontsize=10, color=INK)
    ax2.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["left"].set_color(BASELINE)
    ax2.tick_params(axis="both", length=0)
    ax2.tick_params(axis="y", pad=6)

    bg.text(0.60, 0.712, "Most common mistakes", fontsize=14, color=INK, weight="bold",
            va="center")
    bg.text(0.60, 0.689, "Letter shown  →  letter the model answered  ·  "
            "images (and which signer)", fontsize=10, color=MUTED, va="center")

    # ---- right bottom: takeaways, generated from the numbers
    lines = []
    if S["errors"]:
        by_signer = Counter({s: d["errors"] for s, d in signers.items()})
        s, e = by_signer.most_common(1)[0]
        lines.append(f"Signer {s} accounts for {e} of the {S['errors']} mistakes "
                     f"({e / S['errors']:.0%}).")
    if len(big) >= 2:
        r = sorted(big.items(), key=lambda kv: kv[1]["acc"])
        gap_pts = (r[-1][1]["acc"] - r[0][1]["acc"]) * 100
        lines.append(f"Accuracy differs by {gap_pts:.0f} points between signers: "
                     f"{r[-1][0]} {r[-1][1]['acc']:.1%} vs {r[0][0]} {r[0][1]['acc']:.1%}. "
                     f"The overall number averages the two.")
    worst = sorted(present, key=lambda i: recall[i])[:3]
    if worst and recall[worst[0]] < GOOD_AT:
        lines.append("Weakest letters: " + ", ".join(
            f"{classes[i]} {recall[i]:.0%}" for i in worst if recall[i] < GOOD_AT) + ".")

    bg.text(0.60, 0.325, "Key takeaways", fontsize=14, color=INK, weight="bold", va="center")
    y = 0.295
    for ln in lines:
        wrapped = textwrap.wrap(ln, 62)
        bg.text(0.60, y, "•", fontsize=12, color=ORANGE, va="top")
        bg.text(0.615, y, "\n".join(wrapped), fontsize=11, color=INK2, va="top",
                linespacing=1.45)
        y -= 0.026 * len(wrapped) + 0.022

    if note:
        bg.text(0.05, 0.035, note, fontsize=9.5, color=MUTED, va="center")

    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- figure 2
def plot_confusion(S, classes, path, min_count=2):
    cm, support, recall = S["cm"], S["support"], S["recall"]
    n = len(classes)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    rows, cols = np.where(off >= min_count)
    keep = sorted(set(rows) | set(cols))
    if not keep:
        return None
    k = len(keep)

    sub = cm[np.ix_(keep, keep)].astype(float)
    sup = support[keep].astype(float)
    pct = np.divide(sub * 100, sup[:, None], out=np.zeros_like(sub), where=sup[:, None] > 0)
    diag = np.where(np.eye(k, dtype=bool) & (sub > 0), pct, np.nan)
    offd = np.where(~np.eye(k, dtype=bool) & (sub > 0), pct, np.nan)

    blue_map = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#184f95"])
    orange_map = LinearSegmentedColormap.from_list("o", ["#fbd9c8", "#b8440f"])
    off_max = np.nanmax(offd) if np.isfinite(offd).any() else 1

    size = max(7.5, 0.6 * k + 3.2)
    fig = plt.figure(figsize=(size + 1.2, size + 0.6), dpi=150, facecolor=SURFACE)
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.70], facecolor=SURFACE)
    edges = np.arange(k + 1)
    kw = dict(edgecolors=SURFACE, linewidth=2.5)
    ax.pcolormesh(edges, edges, np.zeros((k, k)), cmap=LinearSegmentedColormap.from_list(
        "e", [EMPTY_CELL, EMPTY_CELL]), **kw)
    ax.pcolormesh(edges, edges, np.ma.masked_invalid(diag), cmap=blue_map, vmin=0, vmax=100, **kw)
    ax.pcolormesh(edges, edges, np.ma.masked_invalid(offd), cmap=orange_map, vmin=0,
                  vmax=max(off_max, 1), **kw)
    ax.set_xlim(0, k), ax.set_ylim(k, 0)

    for i in range(k):
        for j in range(k):
            if sub[i, j] == 0:
                continue
            if i == j:
                rgb = blue_map(pct[i, j] / 100)[:3]
            else:
                rgb = orange_map(min(pct[i, j] / max(off_max, 1), 1))[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            label = f"{pct[i, j]:.0f}" if pct[i, j] >= 0.5 else "<1"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=11,
                    color="white" if lum < 0.5 else INK, weight="bold" if i == j else "normal")

    names = [classes[i] for i in keep]
    ax.set_xticks(np.arange(k) + 0.5), ax.set_yticks(np.arange(k) + 0.5)
    ax.set_xticklabels(names, fontsize=11.5, color=INK)
    ax.set_yticklabels(names, fontsize=11.5, color=INK)
    ax.xaxis.tick_top(), ax.xaxis.set_label_position("top")
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Letter the model answered (predicted)", fontsize=11.5, color=INK2, labelpad=10)
    ax.set_ylabel("Letter that was shown (actual)", fontsize=11.5, color=INK2, labelpad=10)

    fig.text(0.04, 0.955, "Where the model gets confused", fontsize=19, weight="bold",
             color=INK, va="center")
    fig.text(0.04, 0.917, "Each row = all test images of one letter. Numbers are the % of that "
             "letter's images that got each answer.", fontsize=10.5, color=INK2, va="center")
    fig.text(0.04, 0.892, "Blue diagonal = correct. Orange = mistakes (darker = more often).",
             fontsize=10.5, color=INK2, va="center")

    hidden = [i for i in range(n) if i not in keep and support[i] > 0]
    if hidden:
        worst = min(recall[i] for i in hidden)
        msg = (f"Not shown: {', '.join(classes[i] for i in hidden)}. "
               f"Each was recognized correctly at least {worst:.1%} of the time.")
        fig.text(0.04, 0.04, "\n".join(textwrap.wrap(msg, 140)), fontsize=9.5, color=MUTED,
                 va="center")

    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- entry point
def build_report(y_true, y_pred, participants, classes, out_dir,
                 title="ASL fingerspelling recognizer: test results", note=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = summarize(y_true, y_pred, participants, classes)
    plot_summary(S, classes, out_dir / "results_summary.png", title, note)
    plot_confusion(S, classes, out_dir / "confusion_matrix.png")
    return S