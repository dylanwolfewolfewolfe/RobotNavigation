import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
METHODS = ["sparse", "shaped"]
SLIPS = [0.0, 0.2]
SEEDS = [20, 21, 22, 23, 24]

with (RESULTS / "evaluation.csv").open() as f:
    data = list(csv.DictReader(f))


def select(method, slip):
    return [
        r for r in data
        if r["method"] == method
        and float(r["slip"]) == slip
    ]


def metrics(rows):
    n = len(rows)

    successes = [
        r for r in rows if r["outcome"] == "success"
    ]

    hazards = sum(
        r["outcome"] == "hazard" for r in rows
    )

    timeouts = sum(
        r["outcome"] == "timeout" for r in rows
    )

    steps = [
        int(r["steps"]) for r in successes
    ]

    extra_steps = [
        int(r["steps"]) - int(r["shortest_steps"])
        for r in successes
    ]

    return {
        "episodes": n,
        "successes": len(successes),
        "hazards": hazards,
        "timeouts": timeouts,
        "success_pct": round(100 * len(successes) / n, 2),
        "hazard_pct": round(100 * hazards / n, 2),
        "timeout_pct": round(100 * timeouts / n, 2),
        "mean_success_steps": round(np.mean(steps), 2)
        if steps else "",
        "mean_extra_steps": round(np.mean(extra_steps), 2)
        if extra_steps else ""
    }


def save_csv(filename, rows):
    with (RESULTS / filename).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


# 1. Performance by starting position

starts = sorted(set(
    (int(r["start_row"]), int(r["start_col"]))
    for r in data
))

start_results = []

for slip in SLIPS:
    for method in METHODS:
        for row, col in starts:

            trials = [
                r for r in select(method, slip)
                if int(r["start_row"]) == row
                and int(r["start_col"]) == col
            ]

            start_results.append({
                "method": method,
                "slip": slip,
                "start": f"({row},{col})",
                "start_type": trials[0]["start_type"],
                **metrics(trials)
            })

save_csv("per_start_analysis.csv", start_results)


# 2. Performance by training seed

seed_results = []

for slip in SLIPS:
    for method in METHODS:
        for seed in SEEDS:

            trials = [
                r for r in select(method, slip)
                if int(r["seed"]) == seed
            ]

            seed_results.append({
                "method": method,
                "slip": slip,
                "seed": seed,
                **metrics(trials)
            })

save_csv("seed_analysis.csv", seed_results)


# 3. Path efficiency

efficiency_results = []

for slip in SLIPS:
    for method in METHODS:

        trials = select(method, slip)

        efficiency_results.append({
            "method": method,
            "slip": slip,
            **metrics(trials)
        })

save_csv("efficiency_analysis.csv", efficiency_results)


# 4. Starting-position comparison

labels = [f"({r},{c})" for r, c in starts]
x = np.arange(len(labels))
width = 0.35

for slip in SLIPS:

    for i, method in enumerate(METHODS):

        values = [
            r["success_pct"] for r in start_results
            if r["method"] == method
            and r["slip"] == slip
        ]

        plt.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=method
        )

    plt.xticks(x, labels)
    plt.xlabel("Starting position")
    plt.ylabel("Success rate (%)")
    plt.title(f"Success by Start - {int(slip * 100)}% Slip")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"start_success_{int(slip * 100)}.png",
        dpi=200
    )
    plt.close()


# 5. Seed variability comparison

x = np.arange(len(SEEDS))

for slip in SLIPS:

    for i, method in enumerate(METHODS):

        values = [
            r["success_pct"] for r in seed_results
            if r["method"] == method
            and r["slip"] == slip
        ]

        plt.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=method
        )

    plt.xticks(x, SEEDS)
    plt.xlabel("Training seed")
    plt.ylabel("Success rate (%)")
    plt.title(f"Seed Variability - {int(slip * 100)}% Slip")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"seed_success_{int(slip * 100)}.png",
        dpi=200
    )
    plt.close()


# 6. Safety and efficiency comparison

for slip in SLIPS:

    rows = [
        r for r in efficiency_results
        if r["slip"] == slip
    ]

    x = np.arange(3)

    for i, row in enumerate(rows):

        values = [
            row["success_pct"],
            row["hazard_pct"],
            row["timeout_pct"]
        ]

        plt.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=row["method"]
        )

    plt.xticks(x, ["Success", "Hazard", "Timeout"])
    plt.ylabel("Percentage of episodes")
    plt.title(f"Safety Comparison - {int(slip * 100)}% Slip")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"safety_comparison_{int(slip * 100)}.png",
        dpi=200
    )
    plt.close()


# 7. Print results

print("Expanded Safety and Performance Analysis")

for row in efficiency_results:

    print(
        f"\n{row['method']} | "
        f"{row['slip'] * 100:.0f}% slip"
    )

    print("Episodes:", row["episodes"])
    print("Success (%):", row["success_pct"])
    print("Hazards (%):", row["hazard_pct"])
    print("Timeouts (%):", row["timeout_pct"])
    print("Mean successful steps:", row["mean_success_steps"])
    print("Mean extra steps:", row["mean_extra_steps"])

print("\nAnalysis complete. Files saved in results folder.")