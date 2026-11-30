"""Track one training seed's survival frames across evaluation episodes.

The evaluator runs episodes sequentially, so a single seed's per-episode rows
are also a learning curve: regime/demand online updates and the residual world
refit all happen between episodes.  This script slices one seed out of a report,
prints block means and a sparkline, writes a CSV, and renders a dependency-free
SVG line chart with a rolling mean and the refit marker.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

BLOCKS = "▁▂▃▄▅▆▇█"


def _load(path, seed):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = [row for row in data["rows"] if int(row["train_seed"]) == int(seed)]
    rows.sort(key=lambda row: int(row["eval_seed"]))
    refit = None
    for item in data.get("world_refit") or []:
        if int(item.get("seed", -1)) == int(seed):
            refit = item.get("census")
            break
    return rows, refit


def _rolling(values, window):
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(float(np.mean(values[lo:i + 1])))
    return out


def _sparkline(values, width):
    if len(values) > width:
        edges = np.linspace(0, len(values), width + 1).astype(int)
        values = [
            float(np.mean(values[edges[i]:edges[i + 1]]))
            for i in range(width)
        ]
    lo = min(values)
    hi = max(values)
    span = (hi - lo) or 1.0
    return "".join(
        BLOCKS[min(7, int((value - lo) / span * 7))] for value in values
    )


def _svg(rows, rolling, refit, cap, path):
    width, height = 960, 420
    pad_l, pad_r, pad_t, pad_b = 64, 24, 28, 44
    n = len(rows)
    frames = [row["frames"] for row in rows]
    y_max = max(cap, max(frames) or 1)

    def x(i):
        return pad_l + (width - pad_l - pad_r) * (i / max(1, n - 1))

    def y(value):
        return pad_t + (height - pad_t - pad_b) * (1.0 - value / y_max)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d">' % (width, height, width, height),
        '<rect width="100%%" height="100%%" fill="#ffffff"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        value = y_max * frac
        parts.append(
            '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e6e6e6"/>'
            % (pad_l, y(value), width - pad_r, y(value))
        )
        parts.append(
            '<text x="%d" y="%.1f" font-size="11" text-anchor="end" '
            'fill="#666">%d</text>'
            % (pad_l - 6, y(value) + 4, int(value))
        )
    points = " ".join("%.1f,%.1f" % (x(i), y(v)) for i, v in enumerate(frames))
    parts.append(
        '<polyline fill="none" stroke="#2f6fb0" stroke-width="1.4" '
        'points="%s"/>' % points
    )
    smooth = " ".join(
        "%.1f,%.1f" % (x(i), y(v)) for i, v in enumerate(rolling)
    )
    parts.append(
        '<polyline fill="none" stroke="#d1495b" stroke-width="2.4" '
        'points="%s"/>' % smooth
    )
    if refit and refit.get("episodes_seen"):
        idx = min(n - 1, int(refit["episodes_seen"]) - 1)
        parts.append(
            '<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e09f3e" '
            'stroke-width="1.6" stroke-dasharray="6 4"/>'
            % (x(idx), pad_t, x(idx), height - pad_b)
        )
        parts.append(
            '<text x="%.1f" y="%d" font-size="11" fill="#9c6b16">refit '
            'after ep %d</text>'
            % (x(idx) + 4, pad_t + 12, int(refit["episodes_seen"]))
        )
    parts.append(
        '<text x="%d" y="%d" font-size="13" fill="#222">seed survival '
        'frames by evaluation episode (blue) and rolling mean (red)</text>'
        % (pad_l, 18)
    )
    parts.append(
        '<text x="%d" y="%d" font-size="11" fill="#666">episode 1</text>'
        % (pad_l, height - 18)
    )
    parts.append(
        '<text x="%d" y="%d" font-size="11" fill="#666" text-anchor="end">'
        'episode %d</text>' % (width - pad_r, height - 18, n)
    )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--block", type=int, default=10)
    parser.add_argument("--cap", type=float, default=5000.0)
    parser.add_argument("--csv", default="")
    parser.add_argument("--svg", default="")
    args = parser.parse_args()

    rows, refit = _load(args.report, args.seed)
    if not rows:
        raise SystemExit("no rows for seed %d" % args.seed)
    frames = [int(row["frames"]) for row in rows]
    passes = [int(row["passes"]) for row in rows]
    rolling = _rolling(frames, args.window)

    n = len(rows)
    half = n // 2
    print("seed %d: %d episodes, eval %d-%d"
          % (args.seed, n, rows[0]["eval_seed"], rows[-1]["eval_seed"]))
    print("first half mean %.1f | second half mean %.1f | all mean %.1f"
          % (np.mean(frames[:half]), np.mean(frames[half:]), np.mean(frames)))
    capped = [i for i, value in enumerate(frames) if value >= args.cap]
    if capped:
        print("first cap hit: episode %d (eval %d)"
              % (capped[0] + 1, rows[capped[0]]["eval_seed"]))
    if refit:
        print("world refit: episodes_seen=%s frames=%s clean=%s rel_gain=%s "
              "se=%s"
              % (refit.get("episodes_seen"), refit.get("online_frames"),
                 refit.get("last_clean_rows"), refit.get("last_rel_gain"),
                 refit.get("last_se_rel_gain")))

    print("\nblock  eval range   mean  median   max  passes  capped")
    for start in range(0, n, args.block):
        stop = min(n, start + args.block)
        block = frames[start:stop]
        block_pass = passes[start:stop]
        print(" %3d-%3d  %3d-%3d  %6.1f  %6.1f  %4d  %6d  %6d"
              % (start + 1, stop, rows[start]["eval_seed"],
                 rows[stop - 1]["eval_seed"], np.mean(block),
                 np.median(block), max(block), sum(block_pass),
                 sum(1 for value in block if value >= args.cap)))

    print("\nsparkline (episode -> frame, %d bins):" % min(n, 60))
    print("  " + _sparkline(frames, 60))
    print("  min %d, max %d, cap %d" % (min(frames), max(frames), args.cap))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["episode", "eval_seed", "frames", "passes",
                             "rolling_mean"])
            for i, row in enumerate(rows):
                writer.writerow([i + 1, row["eval_seed"], row["frames"],
                                 row["passes"], round(rolling[i], 2)])
        print("\ncsv written to %s" % args.csv)
    if args.svg:
        _svg(rows, rolling, refit, args.cap, args.svg)
        print("svg written to %s" % args.svg)


if __name__ == "__main__":
    main()
