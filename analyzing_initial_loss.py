from nn import Network
from sine_wave_generator import SineWave, plot_sine_wave, pool_sine_wave_points
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import TensorDataset

def to_dataset(wave_list):
    x, y = pool_sine_wave_points(wave_list)
    return TensorDataset(torch.tensor(x, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y, dtype=torch.float32).unsqueeze(1))

num_points = 100
hidden_size = 40
num_waves = 8
rng = np.random.default_rng(1)
torch.manual_seed(1)

wave_list = [SineWave(num_points, rng) for _ in range(num_waves)]
for i in range(len(wave_list)):
    plot_sine_wave(wave_list[i])

networks = [Network(1, hidden_size, 1) for _ in range(100)]
initial_losses = [[] for _ in range(num_waves)]

for network in networks:
    network.fit(wave_list)
    for i in range(len(initial_losses)):
        initial_losses[i].append(network.losses_by_wave[i][0])

for i in range(len(initial_losses)):
    plt.plot(initial_losses[i], label=f"Initial loss on task {i+1}")

plt.legend()
plt.show()

# network_indices = np.arange(len(networks))

# plt.scatter(initial_losses_task_1, network_indices,
#             color='blue', label="Initial loss on task 1")
# plt.scatter(initial_losses_task_2, network_indices,
#             color='red', label="Initial loss on task 2")
# plt.scatter(initial_losses_task_3, network_indices,
#             color='green', label="Initial loss on task 3")

# plt.xlabel("Initial loss")
# plt.ylabel("Network index")

# plt.legend()
# plt.show()