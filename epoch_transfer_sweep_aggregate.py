import matplotlib.pyplot as plt
import numpy as np
import torch

from epoch_transfer_sweep import (
    CPU_THREADS,
    DEVICE,
    EPOCH_COUNTS,
    NUM_RUNS,
    SCENARIOS,
    run_epoch_sweep,
)


def plot_aggregate_initial_loss(results):
    """Plot mean initial loss by epoch budget for each scenario."""
    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    markers = ("o", "s", "^", "D", "v", "P", "X")

    for scenario_index, (name, *_scenario) in enumerate(SCENARIOS):
        run_results = results[name]
        per_run_means = run_results["initial"].mean(axis=2)
        mean_loss = per_run_means.mean(axis=1)
        standard_error = (
            per_run_means.std(axis=1, ddof=1) / np.sqrt(NUM_RUNS)
        )
        confidence_margin = 1.96 * standard_error
        color = colors(scenario_index)

        axis.plot(
            EPOCH_COUNTS,
            mean_loss,
            color=color,
            marker=markers[scenario_index],
            linewidth=1.8,
            label=name,
        )
        axis.fill_between(
            EPOCH_COUNTS,
            mean_loss - confidence_margin,
            mean_loss + confidence_margin,
            color=color,
            alpha=0.15,
        )

    axis.set_title(
        "Aggregate initial loss by training epoch budget\n"
        f"(wave positions 1–50, averaged over {NUM_RUNS} runs)"
    )
    axis.set_xlabel("Epochs trained on each previous wave")
    axis.set_ylabel("Mean initial MSE")
    axis.set_xticks(EPOCH_COUNTS)
    axis.grid(alpha=0.25)
    axis.legend(title="Scenario")
    plt.show()


def main():
    torch.set_num_threads(CPU_THREADS)
    print(f"Running on {DEVICE} with {CPU_THREADS} CPU thread(s)")
    results = run_epoch_sweep()
    plot_aggregate_initial_loss(results)


if __name__ == "__main__":
    main()
