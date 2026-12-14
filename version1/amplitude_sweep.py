import copy

import matplotlib.pyplot as plt
import numpy as np
import torch

from nn import Network


NUM_RUNS = 100
NUM_WAVES = 50
NUM_POINTS = 100
HIDDEN_SIZE = 40
EPOCHS_PER_WAVE = 10
LEARNING_RATE = 0.01
MIN_AMPLITUDE = 0.1
MAX_AMPLITUDE = 3.0
BASE_SEED = 1


def evaluate_loss(network, x_tensor, y_tensor):
    with torch.no_grad():
        return network.loss(network(x_tensor), y_tensor).item()


def run_trial(seed):
    """Train sequentially on amplitude-only waves and record each loss."""
    rng = np.random.default_rng(seed)
    amplitudes = rng.uniform(MIN_AMPLITUDE, MAX_AMPLITUDE, NUM_WAVES)
    x_points = np.linspace(0, 2 * np.pi, NUM_POINTS)
    x_tensor = torch.tensor(x_points, dtype=torch.float32).unsqueeze(1)

    torch.manual_seed(seed)
    network = Network(1, HIDDEN_SIZE, 1)
    network.optimizer = torch.optim.SGD(
        network.parameters(), lr=LEARNING_RATE
    )
    random_baseline = copy.deepcopy(network)

    initial_losses = []
    final_losses = []
    baseline_losses = []

    for amplitude in amplitudes:
        y_points = amplitude * np.sin(x_points)
        y_tensor = torch.tensor(y_points, dtype=torch.float32).unsqueeze(1)

        initial_losses.append(evaluate_loss(network, x_tensor, y_tensor))
        baseline_losses.append(
            evaluate_loss(random_baseline, x_tensor, y_tensor)
        )

        for _ in range(EPOCHS_PER_WAVE):
            network.optimizer.zero_grad()
            loss = network.loss(network(x_tensor), y_tensor)
            loss.backward()
            network.optimizer.step()

        final_losses.append(evaluate_loss(network, x_tensor, y_tensor))

    return (
        np.array(initial_losses),
        np.array(final_losses),
        np.array(baseline_losses),
        amplitudes,
    )


def plot_results(initial_losses, final_losses, baseline_losses):
    wave_numbers = np.arange(1, NUM_WAVES + 1)
    mean_initial = initial_losses.mean(axis=0)
    mean_final = final_losses.mean(axis=0)
    mean_baseline = baseline_losses.mean(axis=0)
    mean_advantage = mean_baseline - mean_initial
    advantage_std = (baseline_losses - initial_losses).std(axis=0)
    x_ticks = np.unique(
        np.linspace(1, NUM_WAVES, min(6, NUM_WAVES), dtype=int)
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    for axis in axes:
        axis.set_xticks(x_ticks)

    axes[0].plot(wave_numbers, mean_initial, label="Sequential: before training")
    axes[0].plot(wave_numbers, mean_final, label="Sequential: after training")
    axes[0].plot(
        wave_numbers,
        mean_baseline,
        "--",
        label="Untrained random initialization",
    )
    axes[0].set_xlabel("Wave number")
    axes[0].tick_params(axis="x", labelbottom=True)
    axes[0].set_ylabel("Mean squared error")
    axes[0].set_title(
        f"Amplitude-only tasks across {NUM_RUNS} runs "
        f"({EPOCHS_PER_WAVE} training epochs per wave)"
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(wave_numbers, mean_advantage, color="tab:purple")
    axes[1].fill_between(
        wave_numbers,
        mean_advantage - advantage_std,
        mean_advantage + advantage_std,
        color="tab:purple",
        alpha=0.2,
        label="Mean +/- 1 SD",
    )
    axes[1].axhline(0, color="black", linewidth=1, linestyle="--")
    axes[1].set_xlabel("Wave number")
    axes[1].set_ylabel("Random baseline loss - sequential initial loss")
    axes[1].set_title("Positive values indicate a warm-start advantage")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    plt.show()


def main():
    trials = [run_trial(BASE_SEED + run) for run in range(NUM_RUNS)]
    initial_losses = np.stack([trial[0] for trial in trials])
    final_losses = np.stack([trial[1] for trial in trials])
    baseline_losses = np.stack([trial[2] for trial in trials])

    mean_advantage = baseline_losses.mean(axis=0) - initial_losses.mean(axis=0)
    lost_advantage = np.flatnonzero(mean_advantage[1:] <= 0)
    if lost_advantage.size:
        wave_index = lost_advantage[0] + 1
        print(
            "The mean warm-start advantage first disappears at "
            f"wave {wave_index + 1}, after {wave_index} previous waves."
        )
    else:
        print(
            "The mean warm-start advantage persists through all "
            f"{NUM_WAVES} waves."
        )

    print("\nMean losses over runs:")
    print("Wave | Initial sequential | Final sequential | Random baseline")
    for index in range(NUM_WAVES):
        print(
            f"{index + 1:4d} | "
            f"{initial_losses[:, index].mean():17.6f} | "
            f"{final_losses[:, index].mean():16.6f} | "
            f"{baseline_losses[:, index].mean():15.6f}"
        )

    plot_results(initial_losses, final_losses, baseline_losses)


if __name__ == "__main__":
    main()
