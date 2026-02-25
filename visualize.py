import numpy as np
import matplotlib.pyplot as plt
from mlp import OptiVizMLP
from dataset import download_and_prepare_mnist


X_train, Y_train, _, _, _, _ = download_and_prepare_mnist()
X_vis = X_train[:1000] # Use only 1000 images for faster computation
Y_vis = Y_train[:1000]


network = OptiVizMLP() 


def generate_random_direction(param):
    # Gaussian normalization filter (Li et al, 2018)
    direction = np.random.randn(*param.shape)
    

    norm_direction = direction * (np.linalg.norm(param) / (np.linalg.norm(direction) + 1e-10))
    return norm_direction

# Generate 'x' direction and 'y' direction for all parameters
direction_1 = {
    "W1": generate_random_direction(network.W1),
    "b1": generate_random_direction(network.b1),
    "W2": generate_random_direction(network.W2),
    "b2": generate_random_direction(network.b2)
}

direction_2 = {
    "W1": generate_random_direction(network.W1),
    "b1": generate_random_direction(network.b1),
    "W2": generate_random_direction(network.W2),
    "b2": generate_random_direction(network.b2)
}


resolution = 20
range_min = -1.0
range_max = 1.0
x_coords = np.linspace(range_min, range_max, resolution)
y_coords = np.linspace(range_min, range_max, resolution)

loss_surface = np.zeros((resolution, resolution))

print(f"Calculating Loss Landscape ({resolution}x{resolution} grid)...")

original_weights = {
    "W1": network.W1.copy(), "b1": network.b1.copy(),
    "W2": network.W2.copy(), "b2": network.b2.copy()
}

for i, x_val in enumerate(x_coords):
    for j, y_val in enumerate(y_coords):
        # W_new = W_orig + x*dir1 + y*dir2
        network.W1 = original_weights["W1"] + (x_val * direction_1["W1"] + y_val * direction_2["W1"])
        network.b1 = original_weights["b1"] + (x_val * direction_1["b1"] + y_val * direction_2["b1"])
        network.W2 = original_weights["W2"] + (x_val * direction_1["W2"] + y_val * direction_2["W2"])
        network.b2 = original_weights["b2"] + (x_val * direction_1["b2"] + y_val * direction_2["b2"])
        
        # Forward pass
        predictions = network.forward(X_vis)
        
        # Calculate Cross-Entropy Loss
        epsilon = 1e-15
        loss = -np.sum(Y_vis * np.log(predictions + epsilon)) / X_vis.shape[0]
        
        loss_surface[j, i] = loss 

print("Plot: ")
X_mesh, Y_mesh = np.meshgrid(x_coords, y_coords)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X_mesh, Y_mesh, loss_surface, cmap='viridis', edgecolor='none', alpha=0.8)


ax.set_title('Loss Landscape around Parameter Space')
ax.set_xlabel('Direction 1')
ax.set_ylabel('Direction 2')
ax.set_zlabel('Loss')

plt.show()