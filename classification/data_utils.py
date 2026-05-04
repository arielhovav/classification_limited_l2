import torch
import numpy as np


def generate_schmidhuber_data(n_samples=200, noise_pct=0.05, seed=42):
    """
    Generates noisy x-axis classification task.
    x1 is signal, x2 is irrelevant noise.
    Includes a specific percentage of label outliers.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Generate 2D Uniform data
    X = np.random.uniform(-2, 2, (n_samples, 2)) ## todo check if needed Gaussian data
    y = (X[:, 0] > 0).astype(float).reshape(-1, 1)
    if noise_pct > 0:
        flip = np.random.choice(n_samples, int(n_samples * noise_pct), replace=False)
        y[flip] = 1 - y[flip]
    return torch.FloatTensor(X), torch.FloatTensor(y)


def generate_diagonal_data(n_samples=200, noise_pct=0.05, seed=42):
    # Experiment 2: x1, x2 are signal (x2 > x1), x3 is noise
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = np.random.uniform(-2, 2, (n_samples, 3))
    y = (X[:, 1] > X[:, 0]).astype(float).reshape(-1, 1)
    if noise_pct > 0:
        flip = np.random.choice(n_samples, int(n_samples * noise_pct), replace=False)
        y[flip] = 1 - y[flip]
    return torch.FloatTensor(X), torch.FloatTensor(y)