import copy

import matplotlib.pyplot as plt
import numpy as np
import torch

from nn import Network


NUM_RUNS = 100
NUM_WAVES = 50
NUM_POINTS = 10
HIDDEN_SIZE = 16
MIN_EPOCHS = 1
MAX_EPOCHS = 50
LEARNING_RATE = 0.01
BASE_SEED = 1
DEVICE = torch.device("cpu")
CPU_THREADS = 1

AMPLITUDE_RANGE = (0.1, 3.0)
OFFSET_RANGE = (-1.0, 1.0)
FREQUENCY_RANGE = (0.5, 2.5)
PHASE_RANGE = (0.0, 2 * np.pi)

SCENARIOS = (
    ("Amplitude only", True, False, False, False),
    ("Phase only", False, False, True, False),
    ("Frequency only", False, True, False, False),
    ("Offset only", False, False, False, True),
    ("Amplitude + phase", True, False, True, False),
    ("Amplitude + phase + frequency", True, True, True, False),
    (
        "Amplitude + phase + frequency + offset",
        True,
        True,
        True,
        True,
    ),
)


def generate_wave_parameters(seed):
    """Create the seeded, shuffled wave sequence used for each run."""
    rng = np.random.default_rng(seed)
    parameters = {
        "amplitudes": rng.uniform(*AMPLITUDE_RANGE, NUM_WAVES),
        "offsets": rng.uniform(*OFFSET_RANGE, NUM_WAVES),
        "frequencies": rng.uniform(*FREQUENCY_RANGE, NUM_WAVES),
        "phases": rng.uniform(*PHASE_RANGE, NUM_WAVES),
    }
    wave_order = rng.permutation(NUM_WAVES)
    return {
        name: values[wave_order]
        for name, values in parameters.items()
    }


def evaluate_loss(network, x_tensor, y_tensor):
    with torch.no_grad():
        return network.loss(network(x_tensor), y_tensor).item()


def run_trial(
    seed,
    parameters,
    epochs_per_wave,
    vary_amplitude,
    vary_frequency,
    vary_phase,
    vary_offset,
):
    """Train sequentially on waves and measure pre/post-training losses."""
    x_points = np.linspace(0, 2 * np.pi, NUM_POINTS)
    x_tensor = torch.tensor(
        x_points, dtype=torch.float32, device=DEVICE
    ).unsqueeze(1)

    torch.manual_seed(seed)
    network = Network(1, HIDDEN_SIZE, 1).to(DEVICE)
    network.optimizer = torch.optim.SGD(
        network.parameters(), lr=LEARNING_RATE
    )
    random_baseline = copy.deepcopy(network)

    initial_losses = []
    final_losses = []
    baseline_losses = []

    for wave_index in range(NUM_WAVES):
        amplitude = (
            parameters["amplitudes"][wave_index]
            if vary_amplitude
            else 1.0
        )
        frequency = (
            parameters["frequencies"][wave_index]
            if vary_frequency
            else 1.0
        )
        phase = (
            parameters["phases"][wave_index]
            if vary_phase
            else 0.0
        )
        offset = (
            parameters["offsets"][wave_index]
            if vary_offset
            else 0.0
        )
        y_points = amplitude * np.sin(frequency * (x_points - phase)) + offset
        y_tensor = torch.tensor(
            y_points, dtype=torch.float32, device=DEVICE
        ).unsqueeze(1)

        initial_losses.append(evaluate_loss(network, x_tensor, y_tensor))
        baseline_losses.append(
            evaluate_loss(random_baseline, x_tensor, y_tensor)
        )

        for _ in range(epochs_per_wave):
            network.optimizer.zero_grad()
            loss = network.loss(network(x_tensor), y_tensor)
            loss.backward()
            network.optimizer.step()

        final_losses.append(evaluate_loss(network, x_tensor, y_tensor))

    return (
        np.array(initial_losses),
        np.array(final_losses),
        np.array(baseline_losses),
    )


def run_epoch_sweep():
    """Run every epoch budget with paired seeds and wave sequences."""
    seeds = range(BASE_SEED, BASE_SEED + NUM_RUNS)
    parameters_by_seed = {
        seed: generate_wave_parameters(seed) for seed in seeds
    }
    results = {}

    for (
        name,
        vary_amplitude,
        vary_frequency,
        vary_phase,
        vary_offset,
    ) in SCENARIOS:
        print(f"Running scenario: {name}")
        epoch_results = {"initial": [], "final": [], "baseline": []}

        for epoch_count in range(MIN_EPOCHS, MAX_EPOCHS + 1):
            trials = [
                run_trial(
                    seed,
                    parameters_by_seed[seed],
                    epoch_count,
                    vary_amplitude,
                    vary_frequency,
                    vary_phase,
                    vary_offset,
                )
                for seed in seeds
            ]
            for metric_index, metric_name in enumerate(epoch_results):
                epoch_results[metric_name].append(
                    np.stack([trial[metric_index] for trial in trials])
                )

            if epoch_count % 10 == 0 or epoch_count == MAX_EPOCHS:
                print(f"  Completed epoch budgets through {epoch_count}")

        results[name] = {
            metric_name: np.stack(values)
            for metric_name, values in epoch_results.items()
        }

    return results


def plot_epoch_summary(results):
    """Show initial loss and warm-start advantage against epoch budget."""
    epoch_counts = np.arange(MIN_EPOCHS, MAX_EPOCHS + 1)
    figure, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for name, run_results in results.items():
        initial = run_results["initial"][:, :, 1:]
        baseline = run_results["baseline"][:, :, 1:]
        advantage_per_run = (baseline - initial).mean(axis=2)

        mean_initial = initial.mean(axis=(1, 2))
        mean_baseline = baseline.mean(axis=(1, 2))
        mean_advantage = advantage_per_run.mean(axis=1)
        std_advantage = advantage_per_run.std(axis=1)

        axes[0].plot(
            epoch_counts,
            mean_initial,
            label=f"{name}: sequential initial",
        )
        axes[0].plot(
            epoch_counts,
            mean_baseline,
            linestyle=":",
            alpha=0.8,
            label=f"{name}: random baseline",
        )
        axes[1].plot(epoch_counts, mean_advantage, label=name)
        axes[1].fill_between(
            epoch_counts,
            mean_advantage - std_advantage,
            mean_advantage + std_advantage,
            alpha=0.15,
        )

        best_index = int(np.argmax(mean_advantage))
        print(
            f"{name}: highest mean warm-start advantage at "
            f"{epoch_counts[best_index]} epochs per wave "
            f"(mean advantage {mean_advantage[best_index]:.6f})"
        )

    axes[0].set_ylabel("Mean initial MSE")
    axes[0].set_title(
        "Initial loss averaged over waves 2–"
        f"{NUM_WAVES}, across {NUM_RUNS} runs"
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize="small", ncol=2)

    axes[1].axhline(0, color="black", linewidth=1, linestyle="--")
    axes[1].set_xlabel("Training epochs per wave")
    axes[1].set_ylabel("Baseline initial MSE - sequential initial MSE")
    axes[1].set_title(
        "Positive values mean previous-wave training improved the starting loss"
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    plt.show()


def plot_advantage_heatmaps(results):
    """Show how warm-start advantage varies by epoch budget and wave."""
    heatmaps = {
        name: (
            run_results["baseline"] - run_results["initial"]
        ).mean(axis=1)
        for name, run_results in results.items()
    }
    color_limit = max(
        np.max(np.abs(values))
        for values in heatmaps.values()
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    image = None
    for axis, (name, values) in zip(axes.flat, heatmaps.items()):
        image = axis.imshow(
            values.T,
            origin="lower",
            aspect="auto",
            extent=(
                MIN_EPOCHS - 0.5,
                MAX_EPOCHS + 0.5,
                0.5,
                NUM_WAVES + 0.5,
            ),
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
        )
        axis.set_title(name)
        axis.set_xlabel("Training epochs per wave")
        axis.set_ylabel("Wave number")
        axis.set_xticks(np.arange(MIN_EPOCHS, MAX_EPOCHS + 1, 10))
        axis.set_yticks(np.arange(1, NUM_WAVES + 1, 10))

    figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Baseline MSE - sequential initial MSE",
    )
    figure.suptitle("Warm-start advantage by epoch budget and wave")
    plt.show()


def main():
    torch.set_num_threads(CPU_THREADS)
    print(f"Running on {DEVICE} with {CPU_THREADS} CPU thread(s)")
    results = run_epoch_sweep()
    plot_epoch_summary(results)
    plot_advantage_heatmaps(results)


if __name__ == "__main__":
    main()
