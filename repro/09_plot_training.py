import argparse
import ast
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    text = Path(path).read_text()
    steps, rows = [], []
    for s, d in re.findall(r"^(\d+) (\{.*\})$", text, re.M):
        steps.append(int(s))
        rows.append(ast.literal_eval(d))
    return steps, rows


def series(rows, key):
    if key == "sampled_synth_ratio":
        out = []
        for r in rows:
            v = r.get("raw_synth_ratio")
            out.append(v if v is not None and v == v else r.get(key, float("nan")))
        return out
    return [r.get(key, float("nan")) for r in rows]


def smooth(values, window):
    if window <= 1:
        return values
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        chunk = [v for v in values[lo:i + 1] if v == v]
        out.append(sum(chunk) / len(chunk) if chunk else float("nan"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--out", default="repro/results/09_training.png")
    p.add_argument("--smooth", type=int, default=5)
    args = p.parse_args()

    labels = args.labels or [Path(f).stem for f in args.logs]
    if len(labels) != len(args.logs):
        p.error("--labels must match the number of logs")

    groups = {}
    for path, label in zip(args.logs, labels):
        steps, rows = load(path)
        if not steps:
            print(f"no training rows in {path}")
            continue
        groups.setdefault(label, []).append((steps, rows))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, members in groups.items():
        for ax, key in ((axes[0], "sampled_avg_reward"), (axes[1], "sampled_synth_ratio")):
            n = min(len(s) for s, _ in members)
            curves = [smooth(series(r, key), args.smooth)[:n] for _, r in members]
            steps = members[0][0][:n]
            mean = [sum(c[i] for c in curves) / len(curves) for i in range(n)]
            line, = ax.plot(steps, mean, label=f"{label} (n={len(curves)})" if len(curves) > 1 else label)
            if len(curves) > 1:
                lo = [min(c[i] for c in curves) for i in range(n)]
                hi = [max(c[i] for c in curves) for i in range(n)]
                ax.fill_between(steps, lo, hi, color=line.get_color(), alpha=0.18)
        finals = [series(r, "sampled_synth_ratio")[-1] for _, r in members]
        print(f"{label}: {len(members)} run(s), final synth {['%.4f' % f for f in finals]}")

    axes[0].set_xlabel("training step")
    axes[0].set_ylabel("sampled_avg_reward")
    axes[0].set_title("Reward")
    axes[1].set_xlabel("training step")
    axes[1].set_ylabel("sampled_synth_ratio")
    axes[1].set_title("Synthesizability")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
