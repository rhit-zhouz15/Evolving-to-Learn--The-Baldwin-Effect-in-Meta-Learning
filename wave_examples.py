"""Plot representative waves from the scenarios in wave_complexity_sweep."""

import matplotlib.pyplot as plt
import numpy as np


NUM_WAVES = 50
NUM_POINTS = 100
BASE_SEED = 1

AMPLITUDE_RANGE = (0.1, 3.0)
OFFSET_RANGE = (-1.0, 1.0)
FREQUENCY_RANGE = (0.5, 2.5)
PHASE_RANGE = (0.0, 2 * np.pi)

SCENARIOS = (
    ("Amplitude only", False, False, False),
    ("Amplitude + phase", False, True, False),
    ("Amplitude + phase + frequency", True, True, False),
    ("Amplitude + phase + frequency + offset", True, True, True),
)


def main():
    rng = np.random.default_rng(BASE_SEED)
    parameters = {
        "amplitudes": rng.uniform(*AMPLITUDE_RANGE, NUM_WAVES),
        "offsets": rng.uniform(*OFFSET_RANGE, NUM_WAVES),
        "frequencies": rng.uniform(*FREQUENCY_RANGE, NUM_WAVES),
        "phases": rng.uniform(*PHASE_RANGE, NUM_WAVES),
    }

    x_points = np.linspace(0, 2 * np.pi, NUM_POINTS)
    wave_indices = np.unique(
        np.linspace(0, NUM_WAVES - 1, 6, dtype=int)
    )

    for name, vary_frequency, vary_phase, vary_offset in SCENARIOS:
        figure, axis = plt.subplots(figsize=(8, 5))
        for wave_index in wave_indices:
            amplitude = parameters["amplitudes"][wave_index]
            frequency = (
                parameters["frequencies"][wave_index]
                if vary_frequency
                else 1.0
            )
            phase = parameters["phases"][wave_index] if vary_phase else 0.0
            offset = parameters["offsets"][wave_index] if vary_offset else 0.0
            y_points = (
                amplitude * np.sin(frequency * (x_points - phase)) + offset
            )
            axis.plot(x_points, y_points, label=f"Wave {wave_index + 1}")

        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.grid(alpha=0.25)
        axis.legend()
        axis.set_title(f"{name} (seed {BASE_SEED})")
        figure.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
