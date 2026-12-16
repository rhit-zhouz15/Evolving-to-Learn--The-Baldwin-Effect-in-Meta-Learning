import copy

import matplotlib.pyplot as plt
import numpy as np
import torch

from nn import Network


NUM_RUNS = 100
NUM_WAVES = 50
NUM_POINTS = 100
HIDDEN_SIZE = 40
EPOCHS_PER_WAVE = 50
LEARNING_RATE = 0.01
BASE_SEED = 1

AMPLITUDE_RANGE = (0.1, 3.0)
OFFSET_RANGE = (-1.0, 1.0)
FREQUENCY_RANGE = (0.5, 2.5)
PHASE_RANGE = (0.0, 2 * np.pi)

SCENARIOS = (
    # ("Amplitude only", False, False, False),
    ("Amplitude + phase", False, True, False),
    ("Amplitude + phase + frequency", True, True, False),
    ("Amplitude + phase + frequency + offset", True, True, True),
)


def generate_wave_parameters(seed):
    """Create reusable parameter sequences for a paired run."""
    rng = np.random.default_rng(seed)
    return {
        "amplitudes": rng.uniform(*AMPLITUDE_RANGE, NUM_WAVES),
        "offsets": rng.uniform(*OFFSET_RANGE, NUM_WAVES),
        "frequencies": rng.uniform(*FREQUENCY_RANGE, NUM_WAVES),
        "phases": rng.uniform(*PHASE_RANGE, NUM_WAVES),
    }


def evaluate_loss(network, x_tensor, y_tensor):
    with torch.no_grad():
        return network.loss(network(x_tensor), y_tensor).item()


def run_trial(seed, parameters, vary_frequency, vary_phase, vary_offset):
    """Train sequentially on waves from one parameter-variation scenario."""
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

    for wave_index in range(NUM_WAVES):
        amplitude = parameters["amplitudes"][wave_index]
        frequency = (
            parameters["frequencies"][wave_index] if vary_frequency else 1.0
        )
        phase = parameters["phases"][wave_index] if vary_phase else 0.0
        offset = parameters["offsets"][wave_index] if vary_offset else 0.0
        y_points = amplitude * np.sin(frequency * (x_points - phase)) + offset
        y_tensor = torch.tensor(y_points, dtype=torch.float32).unsqueeze(1)

        initial_losses.append(
            evaluate_loss(network, x_tensor, y_tensor)
        )
        baseline_losses.append(
            evaluate_loss(random_baseline, x_tensor, y_tensor)
        )

        for _ in range(EPOCHS_PER_WAVE):
            network.optimizer.zero_grad()
            loss = network.loss(network(x_tensor), y_tensor)
            loss.backward()
            network.optimizer.step()

        final_losses.append(
            evaluate_loss(network, x_tensor, y_tensor)
        )

    return (
        np.array(initial_losses),
        np.array(final_losses),
        np.array(baseline_losses),
    )


def plot_results(results):
    """Plot each scenario in the same layout as the amplitude sweep."""
    wave_numbers = np.arange(1, NUM_WAVES + 1)
    x_ticks = np.unique(
        np.linspace(1, NUM_WAVES, min(6, NUM_WAVES), dtype=int)
    )

    for name, run_results in results.items():
        mean_initial = run_results["initial"].mean(axis=0)
        mean_final = run_results["final"].mean(axis=0)
        mean_baseline = run_results["baseline"].mean(axis=0)
        mean_advantage = mean_baseline - mean_initial
        advantage_std = (
            run_results["baseline"] - run_results["initial"]
        ).std(axis=0)

        figure, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
        for axis in axes:
            axis.set_xticks(x_ticks)

        axes[0].plot(
            wave_numbers,
            mean_initial,
            label="Sequential: before training",
        )
        axes[0].plot(
            wave_numbers,
            mean_final,
            label="Sequential: after training",
        )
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
            f"{name}: {NUM_RUNS} runs, "
            f"{EPOCHS_PER_WAVE} training epochs per wave"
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
        axes[1].set_ylabel("Random baseline MSE - sequential initial MSE")
        axes[1].set_title("Positive values indicate a warm-start advantage")
        axes[1].grid(alpha=0.25)
        axes[1].legend()

        figure.tight_layout()

    plt.show()


def main():
    seeds = range(BASE_SEED, BASE_SEED + NUM_RUNS)
    parameters_by_seed = {
        seed: generate_wave_parameters(seed) for seed in seeds
    }
    results = {}

    for name, vary_frequency, vary_phase, vary_offset in SCENARIOS:
        trials = [
            run_trial(
                seed,
                parameters_by_seed[seed],
                vary_frequency,
                vary_phase,
                vary_offset,
            )
            for seed in seeds
        ]
        results[name] = {
            "initial": np.stack([trial[0] for trial in trials]),
            "final": np.stack([trial[1] for trial in trials]),
            "baseline": np.stack([trial[2] for trial in trials]),
        }

    print("First wave where mean warm-start advantage is not positive:")
    for name, run_results in results.items():
        mean_advantage = (
            run_results["baseline"].mean(axis=0)
            - run_results["initial"].mean(axis=0)
        )
        lost_advantage = np.flatnonzero(mean_advantage[1:] <= 0)
        if lost_advantage.size:
            wave_index = lost_advantage[0] + 1
            print(
                f"{name}: wave {wave_index + 1} "
                f"(after {wave_index} previous waves)"
            )
        else:
            print(f"{name}: not within {NUM_WAVES} waves")

    plot_results(results)


if __name__ == "__main__":
    main()
