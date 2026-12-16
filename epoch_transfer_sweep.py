import copy

import matplotlib.pyplot as plt
import numpy as np
import torch

from nn import Network


NUM_RUNS = 100
NUM_WAVES = 50
NUM_POINTS = 10
HIDDEN_SIZE = 16
EPOCH_COUNTS = (10, 20, 30, 40, 50)
EPOCH_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
EPOCH_MARKERS = ("o", "s", "^", "D", "v")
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
    """Create the shared pool of wave parameters."""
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
    """Run each epoch budget with an independent shuffle for every run."""
    seeds = range(BASE_SEED, BASE_SEED + NUM_RUNS)
    wave_pool = generate_wave_parameters(BASE_SEED)
    order_rng = np.random.default_rng(BASE_SEED + NUM_RUNS)
    used_orders = set()
    parameters_by_run_and_epoch = {}
    for epoch_count in EPOCH_COUNTS:
        for seed in seeds:
            wave_order = tuple(
                int(index) for index in order_rng.permutation(NUM_WAVES)
            )
            while wave_order in used_orders:
                wave_order = tuple(
                    int(index) for index in order_rng.permutation(NUM_WAVES)
                )
            used_orders.add(wave_order)
            parameters_by_run_and_epoch[(seed, epoch_count)] = {
                name: values[list(wave_order)]
                for name, values in wave_pool.items()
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

        for epoch_count in EPOCH_COUNTS:
            trials = [
                run_trial(
                    seed,
                    parameters_by_run_and_epoch[(seed, epoch_count)],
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

            print(f"  Completed {epoch_count} epochs per wave")

        results[name] = {
            metric_name: np.stack(values)
            for metric_name, values in epoch_results.items()
        }

    return results


def plot_initial_losses_by_wave(results):
    """Plot initial losses by wave position in a separate figure per scenario."""
    wave_positions = np.arange(1, NUM_WAVES + 1)

    for name, run_results in results.items():
        figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
        initial_by_wave = run_results["initial"].mean(axis=1)
        baseline_by_wave = run_results["baseline"].mean(axis=(0, 1))

        for epoch_index, epoch_count in enumerate(EPOCH_COUNTS):
            axis.plot(
                wave_positions,
                initial_by_wave[epoch_index],
                color=EPOCH_COLORS[epoch_index],
                marker=EPOCH_MARKERS[epoch_index],
                markevery=5,
                markersize=4,
                linewidth=1.5,
                label=f"{epoch_count} epochs",
            )

        axis.plot(
            wave_positions,
            baseline_by_wave,
            color="#4D4D4D",
            linestyle="--",
            linewidth=1.8,
            label="Random-init baseline",
        )
        axis.set_title(
            f"{name}: initial loss across {NUM_WAVES} wave positions "
            f"(averaged over {NUM_RUNS} runs)"
        )
        axis.set_xlabel("Wave position in run")
        axis.set_ylabel("Initial MSE before training on wave")
        axis.set_xticks((1, 10, 20, 30, 40, 50))
        axis.grid(alpha=0.25)
        axis.legend(title="Epochs trained on each previous wave")
    plt.show()


def main():
    torch.set_num_threads(CPU_THREADS)
    print(f"Running on {DEVICE} with {CPU_THREADS} CPU thread(s)")
    results = run_epoch_sweep()
    plot_initial_losses_by_wave(results)


if __name__ == "__main__":
    main()
