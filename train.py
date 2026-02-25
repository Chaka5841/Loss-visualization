import numpy as np
from mlp import OptiVizMLP
from optimizer import Adam, SGD
from dataset import download_and_prepare_mnist, get_accuracy

print("Load data:")
X_train, Y_train, Y_train_raw, X_test, Y_test, Y_test_raw = download_and_prepare_mnist()
print(f"Training data shape: {X_train.shape}")

network = OptiVizMLP(input_size=784, hidden_size=128, output_size=10)

optimizer = Adam(learning_rate=0.001) 

# Hyperparameters
epochs = 10
batch_size = 128
num_batches = X_train.shape[0] // batch_size


print("\nStart Training:")
for epoch in range(epochs):
    
    # Shuffle the data at the start of each epoch
    permutation = np.random.permutation(X_train.shape[0])
    X_train_shuffled = X_train[permutation]
    Y_train_shuffled = Y_train[permutation]
    
    for i in range(num_batches):
        # Extract a mini-batch
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        X_batch = X_train_shuffled[start_idx:end_idx]
        Y_batch = Y_train_shuffled[start_idx:end_idx]
        
        network.forward(X_batch)
        
        network.backward(X_batch, Y_batch)
        
        optimizer.update(network)
        

    train_preds = network.forward(X_train)
    train_acc = get_accuracy(train_preds, Y_train_raw)
    
    test_preds = network.forward(X_test)
    test_acc = get_accuracy(test_preds, Y_test_raw)
    
    print(f"Epoch {epoch + 1}/{epochs} | Train Acc: {train_acc * 100:.2f}% | Test Acc: {test_acc * 100:.2f}%")

print("\nTraining Complete")