import numpy as np

# --- 1. Activation Functions ---

def relu(Z):
    """
    Rectified Linear Unit (ReLU). 
    Returns Z if Z > 0, else 0.
    """
    return np.maximum(0, Z)

def relu_derivative(Z):
    """
    Derivative of ReLU.
    Returns 1 if Z > 0, else 0.
    """
    return Z > 0

def softmax(Z):
    """
    Softmax function for the output layer to get probabilities.
    We subtract the max of Z for numerical stability.
    """
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


# --- 2. The Neural Network Class ---

class OptiVizMLP:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        """
        Initializing the weights and biases.
        """
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        
    def forward(self, X):
        """
        The Forward Pass. 
        """
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = softmax(self.Z2)
        
        return self.A2

    def backward(self, X, Y):
        """
        The Backward Pass.
        X: Input data (batch_size, input_size)
        Y: True labels, one-hot encoded (batch_size, output_size)
        """
        m = X.shape[0] # Number of examples in the batch
        
        # --- Output Layer Gradients ---
        dZ2 = self.A2 - Y 
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)
        
        # --- Hidden Layer Gradients ---
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * relu_derivative(self.Z1)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)
        
        # --- Store Gradients ---
        self.gradients = {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2
        }