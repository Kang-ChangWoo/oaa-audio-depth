"""Build the robustness–clean trade-off figure and table from simgap_oracle scores."""

import os
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


EXPERIMENT = Path(__file__).resolve().parent
FIGS = EXPERIMENT.parents[1] / "analysis/figs"
LOCAL = Path(os.environ.get("HEAR360_RESULTS", "<node-local results dir>"))   # node-local results root (see RESULTS_INDEX.md)
OAA = LOCAL / "augcapture_ft_20261203/score"
SCRATCH = LOCAL / "augcapture_full_20261204/score"
BAT = LOCAL / "augcapture_bat_20261205/score"
ORACLE = LOCAL / "simgap_oracle_20261203"
STYLES = {
    "sweep0.5ms": ("o", "#0072B2"),
    "sweep3ms": ("^", "#D55E00"),
    "floor30": ("s", "#009E73"),
    "floor20": ("D", "#963B79"),
    "tail12db": ("v", "#6555AB"),
}
PROBES = (*STYLES, "tail6db", "eq3dio", "earmean")
# Directory, run stem before the seed, number of requested seeds.
RUNS = {
    "OAA": {
        "Control": (OAA, "oaa_r8_augcap_ctrl_ft", 3),
        "P 0.7": (OAA, "oaa_r8_augcap_ft", 3),
        "+tail": (OAA, "oaa_r8_augtail_ft", 3),
        "8ep P 0.9": (OAA, "oaa_r8_augcap8p9_ft", 1),
        "16ep P 0.9": (OAA, "oaa_r8_augcap16_ft", 2),
        "40ep scratch": (SCRATCH, "oaa_r8_augcap40", 1),
        "P 0.1": (OAA, "oaa_r8_augcap_p01_ft", 3),
        "P 0.2": (OAA, "oaa_r8_augcap_p02_ft", 3),
        "Paired": (OAA, "oaa_r8_augcap_paired_ft", 3),
        "Paired+cons": (OAA, "oaa_r8_augcap_pairedcons_ft", 3),
    },
    "BatVision": {
        "Control": (BAT, "bat_r8_augcap_ctrl_ft", 3),
        "P 0.1": (BAT, "bat_r8_augcap_p01_ft", 3),
        "P 0.2": (BAT, "bat_r8_augcap_p02_ft", 3),
        "P 0.35": (BAT, "bat_r8_augcap_p035_ft", 3),
        "P 0.5": (BAT, "bat_r8_augcap_p05_ft", 3),
        "P 0.7": (BAT, "bat_r8_augcap_ft", 3),
        "Sweep-only": (BAT, "bat_r8_augcap_sweeponly_ft", 3),
        "Floor-only": (BAT, "bat_r8_augcap_flooronly_ft", 3),
        "Paired": (BAT, "bat_r8_augcap_paired_ft", 3),
        "Paired+cons": (BAT, "bat_r8_augcap_pairedcons_ft", 3),
    },
}
BASE = {
    "OAA": ORACLE / "yawstrat/oaa_r8_fin",
    "BatVision": ORACLE / "yawstrat_bat/bat_r8_fin",
}


def read_architecture(arch, skipped):
    sample = None

    def read(path, cond):
        nonlocal sample
        try:
            score = json.loads(path.read_text())
        except FileNotFoundError:
            skipped.append(path)
            return None
        population = (score["subset"], score["n"])
        if sample is None:
            sample = population
        if population != sample or score["cond"] != cond or not isfinite(score["MAE"]):
            raise ValueError(f"Inconsistent evaluation in {path}")
        return score["MAE"]

    def paper(cond):
        return read(Path(f"{BASE[arch]}__{cond}.json"), cond)

    prior = paper("prior")
    rows = {"Paper": {}}
    for cond in ("clean", *PROBES):
        value = paper(cond)
        rows["Paper"][cond] = [] if value is None else [value]
    for label, (directory, stem, count) in RUNS[arch].items():
        scores = rows[label] = {}
        for cond in ("clean", *PROBES):
            scores[cond] = []
            for seed in range(count):
                run = f"{stem}_s{seed}"
                value = read(directory / run / f"{run}__{cond}__last.json", cond)
                if value is not None:
                    scores[cond].append(value)

    clean = rows["Paper"]["clean"]
    gap = prior - clean[0] if prior is not None and clean else None
    if gap is not None and gap <= 0:
        raise ValueError(f"{arch} prior must exceed paper clean")
    control = rows["Control"]["clean"]
    for scores in rows.values():
        values = scores["clean"]
        scores["cost"] = fmean(values) - fmean(control) if values and control else None
        scores["sd"] = stdev(values) if len(values) >= 2 else None
        scores["f"] = {
            p: (fmean(scores[p]) - clean[0]) / gap
            for p in PROBES if gap is not None and scores[p]
        }
    return rows, prior


def table_text(data, priors):
    probes = [p for p in PROBES if p in STYLES or any(
        row[p] for rows in data.values() for row in rows.values())]
    cols = ["Architecture", "Operating point", "Seeds", "Clean MAE ± SD (m)",
            "Clean cost (m)", *probes]
    lines = ["# Robustness versus clean error", "",
             "Probe cells give seed-mean MAE in metres followed by normalized error "
             "f = (MAE − paper clean) / (prior − paper clean). "
             "Clean cost is relative to the architecture’s control mean for every row. "
             "The seed count refers to clean evaluations. Brackets give a probe’s count when it differs. "
             "SD is the sample standard deviation and requires at least two seeds. "
             "OAA P 0.7 uses eight epochs, and +tail adds tail gain at P 0.7.", ""]
    for arch, rows in data.items():
        clean = rows["Paper"]["clean"]
        paper = f"{clean[0]:.6f}" if clean else "—"
        prior = f"{priors[arch]:.6f}" if priors[arch] is not None else "—"
        lines.append(f"- {arch} paper clean {paper} m, prior {prior} m.")
    lines.extend(["", "| " + " | ".join(cols) + " |",
                  "| " + " | ".join(["---"] * len(cols)) + " |"])
    for arch, rows in data.items():
        for label, row in rows.items():
            n = len(row["clean"])
            clean = f"{fmean(row['clean']):.6f}" if n else "—"
            sd = f"{row['sd']:.6f}" if row["sd"] is not None else "—"
            cost = f"{row['cost']:+.6f}" if row["cost"] is not None else "—"
            cells = [arch, label, str(n), f"{clean} ± {sd}", cost]
            for p in probes:
                values = row[p]
                frac = f"{row['f'][p]:.4f}" if p in row["f"] else "—"
                cell = f"{fmean(values):.6f} ({frac})" if values else "—"
                if len(values) != n:
                    cell += f" [n={len(values)}]"
                cells.append(cell)
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def label_points(ax, points):
    """Place the operating-point keys near their markers, including coincident costs."""
    renderer = ax.figure.canvas.get_renderer()
    obstacles = []
    for x, y, _, sd, _ in points:
        left, cy = ax.transData.transform((x - (sd or 0), y))
        right, _ = ax.transData.transform((x + (sd or 0), y))
        obstacles.append(Bbox.from_extents(left - 4, cy - 4, right + 4, cy + 4))
    for x, y, key, _, color in points:
        label = ax.annotate(key, (x, y), xycoords="data", textcoords="offset points",
                            xytext=(0, 0), ha="center", va="center", fontsize=8,
                            color=color, fontweight="bold")
        # Try the nearest free position first. Keep labels inside the axes.
        for radius in (8, 13, 18, 24, 30):
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0),
                           (0.8, 0.8), (-0.8, 0.8), (0.8, -0.8), (-0.8, -0.8)):
                label.set_position((radius * dx, radius * dy))
                box = label.get_window_extent(renderer).padded(1)
                if (ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
                        and not any(box.overlaps(other) for other in obstacles)):
                    break
            else:
                continue
            break
        obstacles.append(box)


def draw_figure(data):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), sharey=True)
    fig.subplots_adjust(left=.07, right=.985, bottom=.25, top=.85, wspace=.13)
    panels = []
    for ax, (arch, rows) in zip(axes, data.items()):
        ax.set_title(arch, loc="left", fontweight="bold")
        ax.set_xlabel("Clean cost relative to control (m, ±1 seed SD)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", linewidth=.6)
        ax.axhline(1, color="#555555", lw=1, ls="--")
        points = []
        for i, (label, row) in enumerate(rows.items()):
            key = chr(ord("A") + i)
            # A panel-specific key lets near-identical clean costs retain their true x.
            col, line = i % 3, i // 3
            ax.text(col / 3, -.23 - line * .065, f"{key}   {label}",
                    transform=ax.transAxes, fontsize=9)
            for p, (marker, color) in STYLES.items():
                if row["cost"] is None or p not in row["f"]:
                    continue
                x, y = row["cost"], row["f"][p]
                ax.errorbar(x, y, xerr=row["sd"], fmt=marker, color=color,
                            ms=5, mec="white", mew=.55, elinewidth=1, capsize=2)
                points.append((x, y, key, row["sd"], color))
        panels.append(points)
        ax.margins(x=.09, y=.09)
    axes[0].set_ylabel("Normalized probe error, f")
    legend = [Line2D([], [], ls="", marker=m, color=c, label=p)
              for p, (m, c) in STYLES.items()]
    legend.append(Line2D([], [], ls="--", lw=1, color="#555555", label="Prior (f = 1)"))
    fig.legend(handles=legend, loc="upper center", ncol=len(legend), frameon=False)
    fig.canvas.draw()
    for ax, points in zip(axes, panels):
        label_points(ax, points)
    fig.savefig(FIGS / "fig_tradeoff.png", dpi=200)
    fig.savefig(FIGS / "fig_tradeoff.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def minimum(rows, limits):
    hits = [(r["cost"], label) for label, r in rows.items() if r["cost"] is not None
            and all(r["f"].get(probe, float("inf")) <= limit for probe, limit in limits)]
    if not hits:
        return "no observed operating point"
    cost, label = min(hits)
    return f"{label} ({cost:+.6f} m)"


def main():
    data, priors, skipped = {}, {}, []
    for arch in RUNS:
        data[arch], priors[arch] = read_architecture(arch, skipped)
    table = table_text(data, priors)
    (EXPERIMENT / "tradeoff_table.md").write_text(table)
    draw_figure(data)
    print(table)
    print("Skipped files:", *(skipped or ["none"]), sep="\n")
    print("\nMinimum observed clean cost | joint sweep0.5ms f ≤ 0.5 and floor30 f ≤ 0.7 | sweep3ms f ≤ 0.6")
    for arch, rows in data.items():
        joint = minimum(rows, [("sweep0.5ms", .5), ("floor30", .7)])
        strong = minimum(rows, [("sweep3ms", .6)])
        print(f"{arch} | {joint} | {strong}")


if __name__ == "__main__":
    main()
