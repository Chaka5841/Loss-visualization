import numpy as np
from mlp import OptiVizMLP
from optimizer import SGD, Momentum, Adam

# --- 1. Setup Data ---
# 5 random images, 10 classes
X = np.random.randn(5, 784) 

# Create specific targets (e.g., class 3, 1, 7, 0, 9)
true_classes = np.array([3, 1, 7, 0, 9])
Y = np.zeros((5, 10))
Y[np.arange(5), true_classes] = 1

# --- 2. Initialize ---
network = OptiVizMLP()
optimizer = Adam(learning_rate=0.01)

print(f"Initial Random Guess for Image 0 (Correct Class: {true_classes[0]}):")
print(f"Probability assigned: {network.forward(X)[0][true_classes[0]]:.4f}")

# --- 3. The Training Loop ---
print("\nTraining on dummy data...")
for epoch in range(101):
    # 1. Forward Pass
    predictions = network.forward(X)
    
    # Calculate Loss (Cross-Entropy) for monitoring
    # Loss = -sum(y_true * log(y_pred))
    epsilon = 1e-15 # prevent log(0)
    loss = -np.sum(Y * np.log(predictions + epsilon)) / 5
    
    # 2. Backward Pass (Calculate Gradients)
    network.backward(X, Y)
    
    # 3. Optimization Step (Update Weights)
    optimizer.update(network)
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

print("\nFinal Guess for Image 0 (Correct Class: {true_classes[0]}):")
print(f"Probability assigned: {network.forward(X)[0][true_classes[0]]:.4f}")