import numpy as np
from mlp import OptiVizMLP

# --- 1. Setup Dummy Data ---
batch_size = 5
input_size = 784
output_size = 10

# Create 5 fake "images"
dummy_X = np.random.randn(batch_size, input_size)

# Create 5 fake "true labels" (one-hot encoded)
# Let's say the correct classes for our 5 images are 3, 1, 7, 0, 9
true_classes = np.array([3, 1, 7, 0, 9])
dummy_Y = np.zeros((batch_size, output_size))
dummy_Y[np.arange(batch_size), true_classes] = 1

# --- 2. Initialize Network ---
print("Initializing OptiVizMLP...")
network = OptiVizMLP(input_size=input_size, hidden_size=128, output_size=output_size)

# --- 3. Test Forward Pass ---
print("\n--- Testing Forward Pass ---")
predictions = network.forward(dummy_X)
print(f"Predictions shape: {predictions.shape} -> (Expected: 5, 10)")
print("Sum of probabilities for the first image:", np.sum(predictions[0])) # Should be very close to 1.0

# --- 4. Test Backward Pass ---
print("\n--- Testing Backward Pass ---")
network.backward(dummy_X, dummy_Y)

# --- 5. Verify Gradient Matrix Shapes ---
# The gradient of a weight matrix MUST have the exact same shape as the weight matrix itself
print("Gradient matrix dimensions:")
print(f"dW1: {network.gradients['W1'].shape} -> (Expected: 784, 128)")
print(f"db1: {network.gradients['b1'].shape} -> (Expected: 1, 128)")
print(f"dW2: {network.gradients['W2'].shape} -> (Expected: 128, 10)")
print(f"db2: {network.gradients['b2'].shape} -> (Expected: 1, 10)")

print("\nIf all expected shapes match, your calculus and linear algebra are flawlessly wired!")