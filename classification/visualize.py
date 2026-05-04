# import matplotlib.pyplot as plt
# import numpy as np
# import torch
#
#
# def plot_generated_data(X, y, title="Schmidhuber Data Visualization"):
#     """
#     Visualizes the generated synthetic data before training.
#     Highlights outliers to show the 'trap' for the model.
#     """
#     # Convert to numpy for matplotlib
#     X_np = X.numpy()
#     y_np = y.numpy().flatten()
#
#     # Identify outliers: where x1 > 0 but y=0, or x1 < 0 but y=1
#     # Rule: Signal is on the x-axis (column 0)
#     is_outlier = ((X_np[:, 0] > 0) & (y_np == 0)) | ((X_np[:, 0] < 0) & (y_np == 1))
#
#     plt.figure(figsize=(10, 6))
#
#     # Plot normal points
#     plt.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], c='red', label='Class 0 (Negative)', alpha=0.5, edgecolors='w')
#     plt.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], c='blue', label='Class 1 (Positive)', alpha=0.5, edgecolors='w')
#
#     # Highlight outliers with a black ring
#     plt.scatter(X_np[is_outlier, 0], X_np[is_outlier, 1], s=100, facecolors='none',
#                 edgecolors='black', linewidths=1.5, label='Outliers (Noise)')
#
#     # Draw the ideal decision boundary (x=0)
#     plt.axvline(0, color='green', linestyle='--', linewidth=2, label='Ideal Rule (x1=0)')
#
#     plt.title(title)
#     plt.xlabel("x1 (Signal)")
#     plt.ylabel("x2 (Irrelevant Noise)")
#     plt.legend()
#     plt.grid(True, linestyle=':', alpha=0.6)
#     plt.show()
#
#
# def plot_decision_boundary(model_weights, X, y, title, ax):
#     """
#     Plots the data points and the decision boundary of a given model.
#     model_weights: tuple (w1, w2, bias)
#     """
#     w1, w2, b = model_weights
#
#     # Create a mesh grid for the background color
#     x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
#     y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
#     xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
#                          np.linspace(y_min, y_max, 100))
#
#     # Calculate predictions across the mesh grid
#     grid_logits = xx * w1 + yy * w2 + b
#     grid_probs = 1 / (1 + np.exp(-grid_logits))
#
#     # Plot background heat-map
#     contour = ax.contourf(xx, yy, grid_probs, levels=20, cmap='RdYlBu', alpha=0.6)
#     ax.set_title(title)
#
#     # Plot the 200 training points
#     scatter = ax.scatter(X[:, 0], X[:, 1], c=y.flatten(), edgecolors='k', cmap='RdYlBu')
#
#     # Add a line showing exactly where the boundary is (prob = 0.5)
#     # Equation: w1*x + w2*y + b = 0  =>  y = (-w1*x - b) / w2
#     if abs(w2) > 1e-4:
#         x_vals = np.array([x_min, x_max])
#         y_vals = (-w1 * x_vals - b) / w2
#         ax.plot(x_vals, y_vals, 'k--', lw=2, label='Boundary')
#     else:
#         # If w2 is 0 (MDL result), the boundary is a vertical line at x = -b/w1
#         ax.axvline(-b / w1, color='k', linestyle='--', lw=2, label='Boundary')
#
#
# def compare_results_viz(results_dict, X, y):
#     """
#     Creates a multi-panel plot comparing all methods.
#     """
#     fig, axes = plt.subplots(1, len(results_dict), figsize=(18, 5))
#
#     for i, (name, weights) in enumerate(results_dict.items()):
#         plot_decision_boundary(weights, X, y, name, axes[i])
#
#     plt.tight_layout()
#     plt.show()


# import matplotlib.pyplot as plt
# import numpy as np
#
#
# def plot_decision_boundary(weights, X, y, title, ax):
#     w1, w2 = weights[0], weights[1]
#     b = weights[-1]
#
#     x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
#     y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
#     xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
#
#     grid_logits = xx * w1 + yy * w2 + b
#     grid_probs = 1 / (1 + np.exp(-grid_logits))
#
#     ax.contourf(xx, yy, grid_probs, levels=20, cmap='RdYlBu', alpha=0.6)
#     ax.scatter(X[:, 0], X[:, 1], c=y.flatten(), edgecolors='k', cmap='RdYlBu', s=20)
#
#     # Draw boundary line
#     if abs(w2) > 1e-4:
#         y_vals = (-w1 * np.array([x_min, x_max]) - b) / w2
#         ax.plot([x_min, x_max], y_vals, 'k--', lw=2)
#     else:
#         ax.axvline(-b / w1, color='k', linestyle='--', lw=2)
#
#     ax.set_title(title)

import numpy as np
import matplotlib.pyplot as plt
import torch

import numpy as np
import matplotlib.pyplot as plt
import torch


def plot_decision_boundary(model, X, y, title, ax):
    """
    Plots the decision boundary for any PyTorch model.
    Works by creating a grid of points and evaluating the model on them.
    """
    # 1. Setup grid based on signal dimensions x1 and x2
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    # 2. Prepare grid input (filling noise dimensions with 0)
    n_features = X.shape[1]
    grid_input_2d = np.c_[xx.ravel(), yy.ravel()]
    grid_input_full = np.zeros((grid_input_2d.shape[0], n_features))
    grid_input_full[:, 0] = grid_input_2d[:, 0]
    grid_input_full[:, 1] = grid_input_2d[:, 1]

    grid_tensor = torch.FloatTensor(grid_input_full)

    # 3. Predict probabilities
    model.eval()
    with torch.no_grad():
        probs = model(grid_tensor).numpy().reshape(xx.shape)
        # Also predict on original X to find errors
        train_preds = (model(X) > 0.5).float()

    # 4. Plotting Decision Surface
    # The 'RdYlBu' colormap shows the transition between classes
    ax.contourf(xx, yy, probs, levels=20, cmap="RdYlBu", alpha=0.6)

    # 5. Scatter plot of data points
    # Points are colored by their TRUE label
    ax.scatter(X[:, 0], X[:, 1], c=y.flatten(), cmap="RdYlBu", edgecolors='k', s=40, zorder=2)

    # Highlight Errors (Outliers the model missed or overfitted to)
    errors = (train_preds != y).flatten()
    ax.scatter(X[errors, 0], X[errors, 1], color='yellow', marker='x', s=60, label='Errors', zorder=3)

    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)