"""HW12: Handwritten digit recognition with neural networks. Due Monday, December 7, 2026.

Complete build_mlp, build_cnn, and train_model. Then train and save both networks, and test them:
    python hw12.py        # trains both networks and saves mlp.pt and cnn.pt
    python evaluate.py    # public tests
Submit hw12.py, mlp.pt, and cnn.pt.
"""
import copy

import torch
from torch import nn

from hw12_support import Standardize, accuracy, load_mnist
from torch.utils.data import DataLoader, TensorDataset

X_train, _, _, _, _, _ = load_mnist()
mean, std = X_train.mean(), X_train.std()

def build_mlp():
    """A new, untrained MLP as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 2 to 4 nn.Linear layers, hidden layers of at most 256 neurons, no convolutions.
    """
    model = nn.Sequential(
        Standardize(mean, std),
        nn.Flatten(), 
        nn.Linear(784, 256), 
        #nn.BatchNorm1d(256),
        nn.ReLU(),
        #nn.Sigmoid(),
        nn.Dropout(0.1),
        nn.Linear(256, 128), 
        #nn.BatchNorm1d(128),
        nn.ReLU(),
        #nn.Sigmoid(),
        nn.Dropout(0.1),
        nn.Linear(128, 10))
    # TODO: e.g., nn.Flatten(), then nn.Linear layers with activations.
    return model


def build_cnn():
    """A new, untrained CNN as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 1 to 3 nn.Conv2d layers (at most 64 channels, kernels at most 5 x 5), then
    1 to 2 nn.Linear layers (hidden layer of at most 128 neurons); at most 100,000 parameters.
    """
    model = nn.Sequential(
        Standardize(mean,std),
        nn.Conv2d(1, 32, 3, padding=1), 
        nn.ReLU(),
        nn.MaxPool2d(2),                       
        nn.Conv2d(32, 64, 3, padding=1), 
        nn.ReLU(),
        nn.MaxPool2d(2),                       
        nn.Flatten(), 
        nn.Dropout(0.2),
        # try dropping out 20% instead of 10%
        #nn.Dropout(0.1),
        nn.Linear(64 * 7 * 7, 10)) 
    # TODO: conv blocks (nn.Conv2d, activation, pooling), then nn.Flatten() and nn.Linear layers.
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained network.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 28) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N,) with the digits 0-9.
    Train only on the training images; use the validation images to choose settings and to monitor training.
    """
    # You choose the loss, optimizer, learning rate, batch size, and any of the training tricks in the lecture slides
    # a lot of this code was taken from the lecture slides
    # mean and std for input 
    #mean, std = X_train.mean(), X_train.std() 
    # use the AdamW optimizer from class
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    # use cross entropy for loss function
    loss_fn = nn.CrossEntropyLoss()
    # shuffle the training data
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    # a cosine learning-rate schedule from class
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best_loss = float("inf")
    # loop through epochs, from class lecture
    for epoch in range(epochs):
        model.train()                
        for images, labels in loader:
            loss = loss_fn(model((images - mean) / std), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        scheduler.step()
        model.eval()            
        with torch.no_grad():
            val_loss = loss_fn(model((X_val - mean) / std), y_val)
        if val_loss < best_loss:
            best_loss, best = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    # TODO: mini-batches, a loss, an optimizer, and the training loop.
    return model


if __name__ == "__main__":
    EPOCHS = {"mlp": 10, "cnn": 10}          # choose the number of epochs for each network
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()     # the test images are for evaluate.py only

    for name, build in (("mlp", build_mlp), ("cnn", build_cnn)):
        model = train_model(build(), X_train, y_train, X_val, y_val, EPOCHS[name])
        torch.save(model.state_dict(), f"{name}.pt")
        print(f"{name.upper()}: validation accuracy {100 * accuracy(model, X_val, y_val):.1f}%, saved {name}.pt")
