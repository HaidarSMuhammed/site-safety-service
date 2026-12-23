"""Rebuild hero.gif, hero.png, gate.png and shares.png from the JSON in results/. No model or data needed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sitesafety.style import AQUA, BG, BLUE, GREY, MUTED, ORANGE, TEXT, use  # noqa: E402

W, H, S = 960, 560, 2
RED, CARD, EDGE, YELLOW = "#eb6263", "#161b22", "#262c36", "#d4a72c"
PIXEL, OUTPUT = ("brightness", "contrast", "sharpness"), ("detections", "confidence")
QUALITY = (("helmet_recall", "missing-helmet recall"), ("vest_recall", "missing-vest recall"), ("map50", "mAP50"))
KINDS = (("dusk", "dusk", ORANGE), ("fog", "fog", GREY), ("blur", "blur", BLUE),
         ("low_resolution", "low resolution", AQUA), ("noise", "noise", YELLOW))


def percent(v):
    return f"{v:.1%}" if 0 < v < 0.01 else f"{v:.0%}"


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size * S)


def blur_states(report):
    """The four measured points: clean images and blur of strength 1 to 3."""
    blur = [c for c in report["conditions"] if c["change"] == "blur"]
    return [report["undisturbed"]] + sorted(blur, key=lambda c: c["strength"])


def frame(states, position):
    """position 0..3; between whole numbers the bars are in motion and no values are written."""
    low = min(int(position), len(states) - 2)
    t = position - low
    measured = t in (0, 1)
    here = states[low + round(t)]
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, colour=TEXT, size=12, bold=False, anchor="la"):
        d.text((x * S, y * S), s, fill=colour, font=font(size, bold), anchor=anchor)

    def box(x0, y0, x1, y1, fill, outline=None, radius=5):
        d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius * S, fill=fill, outline=outline, width=S)

    def mix(get):
        return get(states[low]) * (1 - t) + get(states[low + 1]) * t

    text(20, 12, "Blur the images: what does the monitor see, what does the model lose?", size=18, bold=True)
    text(20, 42, "Gaussian blur on all 50 images of a window, compared with clean images.", MUTED, 13)
    for k, name in enumerate(("clean", "blur radius 1 px", "blur radius 2 px", "blur radius 4 px")):
        x = 20 + k * 156
        active = measured and k == low + round(t)
        box(x, 68, x + 146, 94, BLUE if active else CARD, EDGE)
        text(x + 73, 81, name, "white" if active else MUTED, 12, active, "mm")

    box(20, 106, 500, 522, CARD, EDGE)
    text(36, 118, "Windows that raise the alarm, per signal", size=14, bold=True)
    y = 148
    for title, names, colour in (("from the pixels", PIXEL, BLUE), ("from the model's own output", OUTPUT, ORANGE)):
        text(36, y, title, MUTED, 12)
        y += 24
        for name in names:
            value = mix(lambda s, n=name: s["per_signal"][n])
            text(36, y + 9, name, size=13, anchor="lm")
            box(140, y, 436, y + 18, BG, radius=3)
            if value > 0.004:
                box(140, y, 140 + 296 * value, y + 18, colour, radius=3)
            if measured:
                text(486, y + 9, percent(here["per_signal"][name]), size=13, anchor="rm")
            y += 34
        y += 14
    text(36, 494, "Any signal:", MUTED, 13)
    if measured:
        rate = here["alarm_rate"]
        text(122, 494, f"{percent(rate)} of windows", RED if rate > 0.5 else AQUA, 13, True)

    box(510, 106, 940, 522, CARD, EDGE)
    text(526, 118, "Quality on 200 labelled images", size=14, bold=True)
    text(526, 148, "needs labels; the white tick marks the clean value", MUTED, 12)
    y = 184
    for key, title in QUALITY:
        value, clean = mix(lambda s, k=key: s["quality"][k]), states[0]["quality"][key]
        text(526, y, title, size=13)
        box(526, y + 24, 866, y + 46, BG, radius=3)
        box(526, y + 24, 526 + 340 * value, y + 46, AQUA, radius=3)
        d.line([(526 + 340 * clean) * S, (y + 20) * S, (526 + 340 * clean) * S, (y + 50) * S], fill=TEXT, width=2 * S)
        if measured:
            now = here["quality"][key]
            text(924, y + 35, f"{now:.2f}", size=15, bold=True, anchor="rm")
            if now != clean:
                text(924, y + 2, f"{now - clean:+.2f}", RED if now < clean else AQUA, 12, anchor="ra")
        y += 92
    text(20, 534, "Measured points: clean and three radii (500 random windows each). Bars glide between them "
                  "only for motion.", MUTED, 11)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def hero(report, out):
    states = blur_states(report)
    frames, durations = [], []
    for k in range(len(states)):
        frames.append(frame(states, k))
        durations.append(3500 if k == len(states) - 1 else 2000)
        if k < len(states) - 1:
            for i in range(1, 9):
                t = i / 9
                frames.append(frame(states, k + t * t * (3 - 2 * t)))
                durations.append(70)
    # one palette for the whole animation, from all measured states, so that every colour is in it
    sheet = Image.new("RGB", (W, H * len(states)))
    for k in range(len(states)):
        sheet.paste(frame(states, k), (0, k * H))
    palette = sheet.quantize(160, method=Image.Quantize.MEDIANCUT)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantised[0].save(out / "hero.gif", save_all=True, append_images=quantised[1:], duration=durations,
                      loop=0, optimize=True)
    frame(states, 1).save(out / "hero.png")


def candidates(events, export):
    """[(name, register event, promote event)] for every version that went through the gate."""
    registered = {e["version"]: e for e in events if e["action"] == "register"}
    names = {"onnx_fp32": "champion\nONNX fp32", "int8_dynamic": "int8 dynamic", "int8_static": "int8 static"}
    out = []
    for e in (e for e in events if e["action"] == "promote"):
        r = registered[e["version"]]
        if r["threshold"] != export["threshold"]:
            name = f"threshold {r['threshold']}\n(gate test)"
        else:
            name = next(label for key, label in names.items() if export["variants"][key]["map"] == r["metrics"]["map"])
        out.append((name, r, e))
    return out


def gate_chart(events, export, out):
    use()
    rows = candidates(events, export)
    champion, rules = rows[0][1]["metrics"], rows[0][2]["rules"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True)
    for ax, (key, title), limits in zip(axes, QUALITY, ((0.48, 0.86), (0.53, 0.84), (0.68, 0.84))):
        allowed, floor = champion[key] - rules["max_drop"][key], rules["floors"][key]
        ax.axvspan(limits[0], allowed, color=RED, alpha=0.12, lw=0)
        ax.axvline(allowed, color=RED, lw=1.5)
        ax.axvline(floor, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        for y, (_, r, e) in enumerate(rows):
            value = r["metrics"][key]
            colour = AQUA if e["passed"] else ORANGE
            ax.plot(value, y, "o", ms=10, color=colour, zorder=3)
            ax.text(value, y - 0.22, f"{value:.3f}", ha="center", va="bottom", color=TEXT, fontsize=10,
                    bbox={"facecolor": BG, "edgecolor": "none", "pad": 1}, zorder=4)
        ax.set(xlim=limits, title=title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [name for name, _, _ in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.7)
    fig.suptitle("The release gate: one champion, three rejected candidates", x=0.02, ha="left",
                 fontsize=15, fontweight="bold")
    fig.text(0.02, 0.085, "Red line: champion minus the allowed drop (0.02 recall, 0.01 mAP50). "
                          "Dashed line: absolute floor.", color=MUTED, fontsize=10)
    fig.text(0.02, 0.035, "All four passed the precision and latency rules. Note that the three axes have "
                          "different ranges and do not start at zero.", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(out / "gate.png")
    plt.close(fig)


def shares_chart(report, out):
    use()
    shares = ("0.1", "0.2", "0.3", "0.5", "1.0")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, strength, word in zip(axes, (1, 3), ("weakest", "strongest")):
        for k, (kind, label, colour) in enumerate(KINDS):
            c = next(c for c in report["conditions"] if c["change"] == kind and c["strength"] == strength)
            values = [c["alarm_rate"] if s == "1.0" else c["alarm_rate_by_share"][s] for s in shares]
            x = [i + (k - 2) * 0.165 for i in range(len(shares))]
            ax.bar(x, values, 0.15, color=colour, label=label)
            for xi, v in zip(x, values):
                ax.text(xi, v + 0.02, f"{100 * v:.0f}", ha="center", va="bottom", color=MUTED, fontsize=8)
        ax.set(ylim=(0, 1.18), title=f"{word.capitalize()} simulated change")
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(range(len(shares)), [f"{float(s):.0%} of the window" for s in shares])
    fig.suptitle("Alarm rate (%) when only part of the images changed", x=0.02, ha="left", fontsize=15,
                 fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.text(0.02, 0.065, f"An alarm needs an effect size of at least {report['min_effect']}; a change in a smaller "
                          "share of the window can hardly reach it.", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(out / "shares.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    root = Path(a.results)
    report, events, export = (json.loads((root / f"{n}.json").read_text()) for n in ("drift", "registry", "export"))
    hero(report, root)
    gate_chart(events, export, root)
    shares_chart(report, root)
    print(f"wrote hero.gif, hero.png, gate.png and shares.png to {root}")


if __name__ == "__main__":
    main()
