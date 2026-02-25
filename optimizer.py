import numpy as np

class SGD:
    def __init__(self, learning_rate=0.1):
        self.lr = learning_rate

    def update(self, network):
        grads = network.gradients
        network.W1 -= self.lr * grads["W1"]
        network.b1 -= self.lr * grads["b1"]
        network.W2 -= self.lr * grads["W2"]
        network.b2 -= self.lr * grads["b2"]


class Momentum:
    def __init__(self, learning_rate=0.01, beta=0.9):
        self.lr = learning_rate
        self.beta = beta
        self.velocity = None

    def update(self, network):
        grads = network.gradients
        
        if self.velocity is None:
            self.velocity = {key: np.zeros_like(value) for key, value in grads.items()}
            
        for key in ["W1", "b1", "W2", "b2"]:
            self.velocity[key] = self.beta * self.velocity[key] + (1 - self.beta) * grads[key]
            # network.W1 -= lr * v["W1"]
            getattr(network, key)[:] -= self.lr * self.velocity[key]


class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None # First moment
        self.v = None # Second moment
        self.t = 0    

    def update(self, network):
        grads = network.gradients
        self.t += 1
        
        if self.m is None:
            self.m = {key: np.zeros_like(value) for key, value in grads.items()}
            self.v = {key: np.zeros_like(value) for key, value in grads.items()}
            
        for key in ["W1", "b1", "W2", "b2"]:
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] ** 2)
            
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            
            update_step = self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            getattr(network, key)[:] -= update_step