import numpy as np
import urllib.request
import os

def download_and_prepare_mnist():
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    file_name = "mnist.npz"
    
    if not os.path.exists(file_name):
        print("Downloading MNIST dataset (this might take a minute)...")
        urllib.request.urlretrieve(url, file_name)
        print("Download complete!")
    
    with np.load(file_name) as data:
        X_train_raw = data['x_train']
        Y_train_raw = data['y_train']
        X_test_raw = data['x_test']
        Y_test_raw = data['y_test']
        
    # Reshape 28x28 images to 784-length vectors and normalize pixels to [0, 1]
    X_train = X_train_raw.reshape(X_train_raw.shape[0], 28 * 28) / 255.0
    X_test = X_test_raw.reshape(X_test_raw.shape[0], 28 * 28) / 255.0
    
    def one_hot(Y, num_classes=10):
        one_hot_Y = np.zeros((Y.size, num_classes))
        one_hot_Y[np.arange(Y.size), Y] = 1
        return one_hot_Y
        
    Y_train = one_hot(Y_train_raw)
    Y_test = one_hot(Y_test_raw)
    
    return X_train, Y_train, Y_train_raw, X_test, Y_test, Y_test_raw

def get_accuracy(predictions, Y_true_raw):
    """Calculates the percentage of correct predictions."""
    predicted_classes = np.argmax(predictions, axis=1)
    return np.sum(predicted_classes == Y_true_raw) / Y_true_raw.size