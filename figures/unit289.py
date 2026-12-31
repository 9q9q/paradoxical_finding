"""Static paper version of the SLCA website section 3 view.

Unit 289, strong-inhibition example, final inference step.
One column of a two-column paper.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paths import CHECKPOINT_DIR, FIGURE_DIR, WEBSITE_ASSETS

ASSETS = WEBSITE_ASSETS
OUT = FIGURE_DIR / "slca_unit289_strong_inhibition.png"
UNIT = 289
EXAMPLE = "strong-inhibition"
BAR_COUNT = 8
PATCH = 20
C1 = "c\u2081"

INK = "#1a1a1a"
MUTED = "#666666"
LINE = "#d0d0d0"
GREEN = "#1a8f1a"
DRIVE = "#c4c4c4"

# Restored one-column layout. Type is a bit larger than the 4.58 in version;
# f/g equations are larger still. Height is about 20% above 4.58 in.
FS = 7.4
FS_SMALL = 6.3
FS_TICK = 6.5
FS_BAR = 5.8
FS_CBAR = 5.2
FS_PHI = 8.2
FS_TITLE = 7.7
FS_LETTER = 8.0
FS_EQ = 10.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": FS,
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.6,
    "axes.edgecolor": LINE,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "pdf.fonttype": 42,
})


def load(name):
    return json.loads((ASSETS / name).read_text())


def ranked(drives, unit, count):
    rest = sorted((i for i in range(len(drives)) if i != unit), key=lambda i: drives[i], reverse=True)
    return [unit] + rest[: count - 1]


def feature_pixels(first, second, amp, phi):
    first = np.asarray(first)
    second = np.asarray(second)
    if amp > 1e-3:
        return amp * np.cos(phi) * first + amp * np.sin(phi) * second
    return first


def format_bar_tick(value):
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.1f}"


def show_map(ax, pixels, limit, title=None, color=INK, pad=3):
    img = np.asarray(pixels, dtype=float).reshape(PATCH, PATCH)
    ax.imshow(img, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=FS, color=color, pad=pad)


def add_colorbar(fig, box, limit):
    ax = fig.add_axes(box)
    ax.set_facecolor("white")
    grad = np.linspace(limit, -limit, 256)[:, None]
    ax.imshow(grad, cmap="gray", vmin=-limit, vmax=limit, aspect="auto", extent=(0, 1, -limit, limit))
    ax.set_xticks([])
    ax.set_yticks([limit, -limit])
    ax.set_yticklabels([f"{limit:.2f}", f"-{limit:.2f}"])
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelsize=FS_CBAR, length=0, pad=1.4, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def style_axes(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=1.5)


def main():
    infer = load(f"infer_{UNIT}.json")
    import torch
    from models import as_subspace_dictionary
    dictionary = as_subspace_dictionary(
        torch.load(
            CHECKPOINT_DIR / "Phi.pt",
            map_location="cpu", weights_only=False,
        )
    )
    stc = load("stc.json")
    crf = load("crf.json")
    ex = next(e for e in infer["examples"] if e["id"] == EXAMPLE)
    unit = next(u for u in stc["units"] if u["id"] == UNIT)
    curve = next(u for u in crf["units"] if u["unitId"] == UNIT)

    nat = ex["naturalTrace"]
    mat = ex["matchedTrace"]
    last = len(nat["amp"]) - 1
    n_steps = infer["nSteps"]

    sides = [
        ("natural", INK, nat, ex["natural"], ex["naturalDrive"], False),
        ("matched noise", GREEN, mat, ex["matched"], ex["matchedDrive"], True),
    ]
    ids = {name: ranked(drive, UNIT, BAR_COUNT) for name, _c, _t, _i, drive, _n in sides}

    peak = 0.1
    for name, _c, trace, _i, drive, _n in sides:
        for uid in ids[name]:
            peak = max(peak, drive[uid], max(frame[uid] for frame in trace["amps"]))

    img_limit = max(np.abs(ex["natural"]).max(), np.abs(ex["matched"]).max())

    LEFT = 0.40
    RIGHT = 3.22
    pitch = (RIGHT - LEFT) / BAR_COUNT
    bw = pitch * 0.78
    # a/b maps match the d/e patch size; grow the canvas by the extra top-row height.
    H = 5.50 + 2.0 * (bw - 0.24)
    W = 3.50
    fig = plt.figure(figsize=(W, H), dpi=200, facecolor="white")

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    def panel_letter(letter, x, y):
        fig.text(x / W, y / H, letter, fontsize=FS_LETTER, fontweight="bold", color=INK,
                 ha="left", va="top")

    # Row 1: filters (a) beside images (b), matching the restored one-column figure.
    m = bw
    filter_limit = max(
        np.abs(unit["dictFirst"]).max(), np.abs(unit["dictSecond"]).max(), np.abs(np.asarray(unit["stc"])).max()
    )
    col2 = 1.10
    eig_y = 4.38
    phi_y = eig_y + m + 0.34
    maps = (
        (0.38, phi_y, rf"$\Phi_{{{UNIT}}}^{{(1)}}$", unit["dictFirst"], FS_PHI),
        (col2, phi_y, rf"$\Phi_{{{UNIT}}}^{{(2)}}$", unit["dictSecond"], FS_PHI),
        (0.38, eig_y, "significant\neigenvector 1", unit["stc"][0], FS_SMALL),
        (col2, eig_y, "significant\neigenvector 2", unit["stc"][1], FS_SMALL),
    )
    for cx, cy, title, pix, title_size in maps:
        ax_m = fig.add_axes(rect(cx, cy, m, m))
        show_map(ax_m, pix, filter_limit)
        title_pad = 5 if title.startswith(r"$\Phi") else 2
        ax_m.set_title(title, fontsize=title_size, color=INK, pad=title_pad)
    eig2_title_right = col2 + m / 2 + 0.32
    add_colorbar(fig, rect(eig2_title_right + 0.05, eig_y, 0.036, phi_y + m - eig_y), filter_limit)
    panel_letter("a", 0.04, phi_y + m + 0.24)

    img_x, recon_x = 2.32, 2.90
    big = bw
    b_phi_y = phi_y
    b_eig_y = eig_y
    for row, (name, color, trace, image, _d, _n) in enumerate(sides):
        y = b_phi_y if row == 0 else b_eig_y
        show_map(fig.add_axes(rect(img_x, y, big, big)), image, img_limit,
                 "image" if row == 0 else None, pad=5)
        show_map(fig.add_axes(rect(recon_x, y, big, big)), trace["recon"][last], img_limit,
                 "reconstruction" if row == 0 else None, pad=5)
        label = "matched\nnoise" if name == "matched noise" else name
        fig.text((img_x - 0.05) / W, (y + big / 2) / H, label, color=color, fontsize=FS,
                 va="center", ha="right", linespacing=1.05)
    add_colorbar(fig, rect(3.22, b_eig_y, 0.034, b_phi_y + big - b_eig_y), img_limit)
    panel_letter("b", 1.86, phi_y + m + 0.24)

    # Row 2: CRF.
    crf_top = min(eig_y, b_eig_y) - 0.14
    crf_h = 0.64
    crf_x, crf_y, crf_w = LEFT, crf_top - 0.88, RIGHT - LEFT
    ax = fig.add_axes(rect(crf_x, crf_y, crf_w, crf_h))
    for key, color in (("natural", INK), ("matched", GREEN)):
        c = curve[key]
        x = np.array(c["c1"], dtype=float)
        mn = np.array([np.nan if v is None else v for v in c["mean"]], dtype=float)
        s = np.array([0 if v is None else v for v in c["sem"]], dtype=float)
        ok = ~np.isnan(mn)
        ax.errorbar(x[ok], mn[ok], yerr=s[ok], color=color, lw=1.1, marker="o", ms=3.0,
                    capsize=1.8, elinewidth=0.7, capthick=0.7)
    ax.axvline(0, color=LINE, lw=0.6, zorder=0)
    ax.axvline(ex["c1"], color=INK, lw=1.1, linestyle=(0, (1.4, 1.8)), zorder=1)
    ymax = 0.0
    for key in ("natural", "matched"):
        mn = np.array([np.nan if v is None else v for v in curve[key]["mean"]], dtype=float)
        s = np.array([0 if v is None else v for v in curve[key]["sem"]], dtype=float)
        ymax = max(ymax, np.nanmax(mn + s))
    ax.set_ylim(0, max(6.4, ymax * 1.16))
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel(C1, fontsize=FS, color=INK, labelpad=2)
    ax.set_ylabel("amplitude", fontsize=FS, color=INK, labelpad=2)
    style_axes(ax)
    fig.text((crf_x + crf_w / 2) / W, crf_top / H, f"unit {UNIT} contrast response function",
             ha="center", va="top", fontsize=FS_TITLE, color=INK)
    panel_letter("c", 0.04, crf_top)

    # Rows 3-4: 8 basis maps with drive and amplitude bars.
    left, right = LEFT, RIGHT
    y_bar_d = 2.36
    row_gap = 0.90
    h_bar = 0.26
    map_gap = 0.06
    bar_ticks = [0.0, peak / 2.0, peak]
    for row, (name, color, trace, _i, drive, noise) in enumerate(sides):
        y_bar = y_bar_d - row * row_gap
        y_map = y_bar + h_bar + map_gap
        fig.text(left / W, (y_map + bw + 0.02) / H, name, color=color, fontsize=FS, va="bottom", ha="left")
        s_ax = fig.add_axes(rect(left, y_bar, right - left, h_bar))
        s_ax.set_facecolor("white")
        s_ax.set_xlim(0, 1)
        s_ax.set_ylim(0, peak * 1.04)
        s_ax.set_xticks([])
        s_ax.set_yticks(bar_ticks)
        s_ax.set_yticklabels([format_bar_tick(tick) for tick in bar_ticks])
        s_ax.tick_params(axis="y", labelsize=FS_TICK, pad=1.5)
        for side in ("top", "right", "bottom"):
            s_ax.spines[side].set_visible(False)
        s_ax.spines["left"].set_color(MUTED)
        for col, uid in enumerate(ids[name]):
            amp = trace["amps"][last][uid]
            phi = trace["phis"][last][uid]
            if str(uid) in infer["dictFirst"]:
                first, second = infer["dictFirst"][str(uid)], infer["dictSecond"][str(uid)]
            else:
                first = np.round(dictionary[:, uid, 0].numpy().astype(float), 6)
                second = np.round(dictionary[:, uid, 1].numpy().astype(float), 6)
            pix = feature_pixels(first, second, amp, phi)
            lim = max(np.abs(pix).max(), 1e-9)
            cx = left + col * (right - left - bw) / (BAR_COUNT - 1)
            m_ax = fig.add_axes(rect(cx, y_map, bw, bw))
            m_ax.set_facecolor("white")
            m_ax.imshow(pix.reshape(PATCH, PATCH), cmap="gray", vmin=-lim, vmax=lim, interpolation="nearest")
            m_ax.set_xticks([])
            m_ax.set_yticks([])
            if amp <= 1e-3:
                m_ax.patch.set_alpha(0)
                m_ax.images[0].set_alpha(0.38)
            for spine in m_ax.spines.values():
                spine.set_visible(False)
            b_ax = fig.add_axes(rect(cx, y_bar, bw, h_bar))
            b_ax.set_facecolor("white")
            b_ax.bar([0], [max(drive[uid], 0)], width=0.8, color=DRIVE)
            b_ax.bar([0], [max(amp, 0)], width=0.8, color=GREEN if noise else INK)
            b_ax.set_ylim(0, peak * 1.04)
            b_ax.set_xlim(-0.6, 0.6)
            b_ax.axis("off")
            fig.text((cx + bw / 2) / W, (y_bar - 0.02) / H, str(uid), ha="center", va="top",
                     fontsize=FS_BAR, color=INK)

    bar_map = bw
    panel_letter("d", 0.04, y_bar_d + h_bar + map_gap + bar_map + 0.16)
    panel_letter("e", 0.04, y_bar_d - row_gap + h_bar + map_gap + bar_map + 0.16)

    # Row 5: amplitude and inhibition traces, side by side.
    steps = np.arange(last + 1)
    inhib_eq = (
        r"\frac{\mathbf{b}_{289}^{\top}}{\|\mathbf{b}_{289}\|_2}"
        r"\,\sum_{j \neq 289}"
        r"\mathbf{\Phi}_{289}^{\top}"
        r"\mathbf{\Phi}_j"
        r"\mathbf{a}_j"
    )
    trace_y, trace_h, trace_w = 0.28, 0.28, 1.22
    trace_gap = 1.58
    captions = (
        (f"amplitude of unit {UNIT}", rf"$\|\mathbf{{a}}_{{{UNIT}}}\|_2$"),
        (f"inhibition onto unit {UNIT}", rf"${inhib_eq}$"),
    )
    title_top = 1.16
    caption_gap = 0.03
    eq_drop = 0.16
    for col, (key, caption) in enumerate(zip(("amp", "inhib"), captions)):
        ax_x = LEFT + col * trace_gap
        ax = fig.add_axes(rect(ax_x, trace_y, trace_w, trace_h))
        ax.plot(steps, nat[key], color=INK, lw=1.2)
        ax.plot(steps, mat[key], color=GREEN, lw=1.2)
        vals = np.concatenate([nat[key], mat[key]])
        lo = min(0.0, vals.min())
        hi = max(vals.max(), 0.1)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)
        ax.set_xlim(0, n_steps)
        ax.set_xticks([0, n_steps])
        ax.set_xlabel("inference step", fontsize=FS, color=INK, labelpad=2)
        style_axes(ax)
        ax.tick_params(axis="x", pad=1.5)
        ax.tick_params(axis="y", pad=1.5)
        yticks = [tick for tick in ax.get_yticks() if tick >= lo - 1e-9 and tick <= hi + pad + 1e-9]
        ax.set_yticks(yticks)
        ax.set_yticklabels(["" if abs(tick) < 1e-9 else f"{tick:g}" for tick in yticks])
        line1, line2 = caption
        fig.text((ax_x + trace_w / 2) / W, title_top / H, line1, ha="center", va="top",
                 fontsize=FS_TITLE, color=INK)
        fig.text((ax_x + trace_w / 2) / W, (title_top - eq_drop - caption_gap) / H, line2,
                 ha="center", va="top", fontsize=FS_EQ, color=INK)

    panel_letter("f", 0.04, title_top)
    panel_letter("g", LEFT + trace_gap - 0.20, title_top)

    png_dpi = 300
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=png_dpi, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(OUT) as im:
        pal = im.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=256, dither=Image.Dither.NONE)
        pal.save(OUT, dpi=(png_dpi, png_dpi), optimize=True, compress_level=9)
    print("wrote", OUT, "size_in", (W, H), "fonts_pt", FS, "eq_pt", FS_EQ)


if __name__ == "__main__":
    main()
