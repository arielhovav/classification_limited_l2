# import numpy as np
# import torch
# import torch.nn as nn
# from data_utils import generate_schmidhuber_data
# from experiment import run_all_trainings
# from models import evaluate_any_model
# from visualize import plot_generated_data, compare_results_viz
#
#
#
# def main():
#     # 1. Generate Data (Training and TEST SET)
#     X_train, y_train = generate_schmidhuber_data(n_samples=200, noise_pct=0.05)
#     X_test, y_test = generate_schmidhuber_data(n_samples=1000, noise_pct=0.0)  # Clean Test Set
#
#     # 2. Visualize Initial Data
#     plot_generated_data(X_train, y_train)
#     plot_generated_data(X_test, y_test)
#
#     # 3. Run Training
#     print("Training all models.")
#     trained_results = run_all_trainings(X_train, y_train)
#
#     # 4. Evaluation on TEST SET
#     print(f"\n{'Method':<20} | {'Test Acc':<10} | {'w2 (Noise)':<10}")
#     print("-" * 45)
#
#     for name, weights in trained_results.items():
#         # Evaluate on both sets
#         train_acc = evaluate_any_model(weights, X_train, y_train)
#         test_acc = evaluate_any_model(weights, X_test, y_test)
#
#         w2 = weights[1]
#         print(f"{name:<20} | {train_acc:<10.2%} | {test_acc:<10.2%} | {w2:<10.4f}")
#
#     # 5. Visualize Boundaries
#     # compare_results_viz(trained_results, X_train.numpy(), y_train.numpy())
#
#
# if __name__ == "__main__":
#     main()

#
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import matplotlib.pyplot as plt
# import numpy as np
# from data_utils import generate_schmidhuber_data, generate_diagonal_data
# from models import SimpleNeuron, MDLGeneticAlgorithm, evaluate_any_model
# from visualize import plot_decision_boundary
#
#
# def run_gradient_descent(X, y, use_l2=False, use_lim=False):
#     """Trains a neuron using standard SGD, with optional L2 or Precision constraints."""
#     model = SimpleNeuron(in_features=X.shape[1])
#     wd = 0.01 if use_l2 else 0
#     t = 0.0001
#     opt = optim.SGD(model.parameters(), lr=0.5, weight_decay=wd)
#
#     for _ in range(5000):
#         opt.zero_grad()
#         nn.BCELoss()(model(X), y).backward()
#         opt.step()
#         if use_lim:
#             # Rounding weights to simulate limited precision
#             with torch.no_grad():
#                 for p in model.parameters():
#                     p.copy_(torch.round(p /t) * t)
#
#     w = model.linear.weight.detach().numpy().flatten()
#     b = model.linear.bias.detach().item()
#     return np.append(w, b)
#
#
# def main():
#     # User Input Interface
#     choice = input("Choose Experiment: (1) x1 > 0 | (2) x2 > x1: ")
#     noise = float(input("Enter label noise % (e.g. 0.05): "))
#
#     if choice == "1":
#         X_train, y_train = generate_schmidhuber_data(30, noise)
#         X_test, y_test = generate_schmidhuber_data(1000, 0)
#         labels = ["w1 (Sig)", "w2 (Noise)", "bias"]
#     else:
#         X_train, y_train = generate_diagonal_data(70, noise)
#         X_test, y_test = generate_diagonal_data(1000, 0)
#         labels = ["w1 (Sig)", "w2 (Sig)", "w3 (Noise)", "bias"]
#
#     print("\nTraining models...")
#
#     results = {
#         "No Reg": run_gradient_descent(X_train, y_train),
#         "Standard L2": run_gradient_descent(X_train, y_train, use_l2=True),
#         "Limited L2": run_gradient_descent(X_train, y_train, use_l2=True, use_lim=True),
#      #  "MDL Genetic": MDLGeneticAlgorithm(X_train, y_train).evolve(400)
#     }
#
#     # Visualizing 4 models side by side
#     fig, axes = plt.subplots(1, 4, figsize=(22, 5))
#     print(f"\n{'Method':<15} | {'Train Acc':<10} | {'Test Acc':<10} | Weights")
#     print("-" * 85)
#
#     for i, (name, w) in enumerate(results.items()):
#         train_acc = evaluate_any_model(w, X_train, y_train)
#         test_acc = evaluate_any_model(w, X_test, y_test)
#
#         weight_str = ", ".join([f"{labels[j]}: {w[j]:.3f}" for j in range(len(w))])
#         print(f"{name:<15} | {train_acc:<10.2%} | {test_acc:<10.2%} | {weight_str}")
#         plot_decision_boundary(w, X_train.numpy(), y_train.numpy(), name, axes[i])
#
#     plt.tight_layout()
#     plt.show()
#
#
# if __name__ == "__main__":
#     main()

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import matplotlib.pyplot as plt
# import numpy as np
# from data_utils import generate_schmidhuber_data, generate_diagonal_data
# from models import SimpleNeuron, HiddenLayerNet, get_mdl_nats  # Updated
# from visualize import plot_decision_boundary
#
#
# def weights_to_model(weights, in_features):
#     """Injects flat numpy weights into a PyTorch SimpleNeuron skeleton."""
#     model = SimpleNeuron(in_features)
#     with torch.no_grad():
#         model.linear.weight.copy_(torch.from_numpy(weights[:-1]).reshape(1, -1))
#         model.linear.bias.copy_(torch.from_numpy(np.array([weights[-1]])))
#     return model
#
#
# def run_training(X, y, model_type="simple", use_l2=False, use_lim=False):
#     """Generic training function for both Simple Neuron and Hidden Layer."""
#     if model_type == "simple":
#         model = SimpleNeuron(in_features=X.shape[1])
#     else:
#         model = HiddenLayerNet(in_features=X.shape[1], hidden_size=20)
#
#     lr = 0.1  # High LR to push for overfitting
#     wd = 0.001 if use_l2 else 0
#     t = 0.0001  # Precision width as mentioned in Hinton's paper
#     optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=wd)
#
#     for _ in range(5000):
#         optimizer.zero_grad()
#         loss = nn.BCELoss()(model(X), y)
#         loss.backward()
#         optimizer.step()
#
#         if use_lim:
#             # Rounding weights to simulate limited precision/MDL
#             with torch.no_grad():
#                 for p in model.parameters():
#                     p.copy_(torch.round(p / t) * t)
#     return model
#
#
# def main():
#     # User selects model complexity
#     arch_choice = input("Select Architecture: (S)imple Neuron | (H)idden Layer: ").lower()
#     model_type = "simple" if arch_choice == 's' else "hidden"
#
#     choice = input("Choose Experiment: (1) x1 > 0 | (2) x2 > x1: ")
#     noise = float(input("Enter label noise % (e.g. 0.05): "))
#
#     # Data generation (using smaller samples for better transparency)
#     if choice == "1":
#         X_train, y_train = generate_schmidhuber_data(30, noise)
#         X_test, y_test = generate_schmidhuber_data(3000, 0)
#     else:
#         X_train, y_train = generate_diagonal_data(30, noise)
#         X_test, y_test = generate_diagonal_data(3000, 0)
#
#     print(f"\nTraining {model_type} models...")
#
#     modes = [
#         ("No Reg", False, False),
#         ("Standard L2", True, False),
#         ("Limited L2", True, True)
#     ]
#
#     results = {}
#     for name, l2, lim in modes:
#         results[name] = run_training(X_train, y_train, model_type, l2, lim)
#
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))
#
#     print(f"\n{'Method':<15} | {'Train Acc':<10} | {'Test Acc':<10} | {'MDL (Nats)'}")
#     print("-" * 75)
#
#     for i, (name, model) in enumerate(results.items()):
#         # Evaluation
#         with torch.no_grad():
#             tr_acc = ((model(X_train) > 0.5).float() == y_train).float().mean().item()
#             ts_acc = ((model(X_test) > 0.5).float() == y_test).float().mean().item()
#             nats = get_mdl_nats(model, X_train, y_train)
#
#         print(f"{name:<15} | {tr_acc:<10.2%} | {ts_acc:<10.2%} | {nats:.2f}")
#
#         plot_decision_boundary(model, X_train, y_train, name, axes[i])
#
#         # Inspection of noise weights for transparency
#         if model_type == "hidden":
#             noise_w = model.hidden.weight[:, 2:].abs().mean().item()
#             print(f"   > Noise Weights Avg Abs: {noise_w:.4f}")
#         else:
#             # For simple neuron, print the actual weights
#             w = model.linear.weight.detach().numpy().flatten()
#             print(f"   > Weights: {w}")
#
#     plt.tight_layout()
#     plt.show()
#
# if __name__ == "__main__":
#     main()

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from data_utils import generate_schmidhuber_data, generate_diagonal_data
from models import SimpleNeuron, HiddenLayerNet, MDLGeneticAlgorithm, get_mdl_nats
from visualize import plot_decision_boundary


def weights_to_model(weights, in_features):
    """Helper to convert flat GA weights into a PyTorch model for visualization."""
    model = SimpleNeuron(in_features)
    with torch.no_grad():
        model.linear.weight.copy_(torch.from_numpy(weights).reshape(1, -1))
        # model.linear.weight.copy_(torch.from_numpy(weights[:-1]).reshape(1, -1))
        # model.linear.bias.copy_(torch.from_numpy(np.array([weights[-1]])))
    return model


def run_sgd_training(X, y, model_type="simple", use_l2=False, use_lim=False):
    """Standard Gradient Descent training."""
    if model_type == "simple":
        model = SimpleNeuron(in_features=X.shape[1])
    else:
        model = HiddenLayerNet(in_features=X.shape[1], hidden_size=20)

    lr = 0.1
    wd = 0.005 if use_l2 else 0
    t = 0.0001 # Precision step for Hinton's Limited Precision
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=wd)

    for _ in range(5000):
        optimizer.zero_grad()
        loss = nn.BCELoss()(model(X), y)
        loss.backward()
        optimizer.step()

        if use_lim:
            # Apply Hinton's rounding constraint (non-differentiable step)
            with torch.no_grad():
                for p in model.parameters():
                    p.copy_(torch.round(p / t) * t)
    return model

def main():
    # User selects task and noise
    arch_choice = input("Select Architecture: (S)imple Neuron | (H)idden Layer: ").lower()
    model_type = "simple" if arch_choice == 's' else "hidden"
    choice = input("Choose Experiment: (1) x1 > 0 | (2) x2 > x1: ")
    noise = float(input("Enter label noise % (e.g. 0.15): "))

    # Generate data (small training set to highlight regularization benefits)
    if choice == "1":
        X_train, y_train = generate_schmidhuber_data(200, noise)
        X_test, y_test = generate_schmidhuber_data(120000, 0)
    else:
        X_train, y_train = generate_diagonal_data(200, noise)
        X_test, y_test = generate_diagonal_data(120000, 0)

    results = {}

    # 1. Run 3 types of Gradient-based models
    print(f"\nTraining SGD-based models...")
    modes = [
        ("No Reg", False, False),
        ("Standard L2", True, False),
        ("Limited L2", True, True)
    ]
    for name, l2, lim in modes:
        results[name] = run_sgd_training(X_train, y_train, model_type, l2, lim)

    # 2. Run Abudi's MDL via Genetic Algorithm
    print("Running Abudi's MDL (Genetic Algorithm)...")
    ga = MDLGeneticAlgorithm(X_train, y_train, pop_size=150)
    best_weights = ga.evolve(generations=500)
    results["Abudi MDL (GA)"] = weights_to_model(best_weights, X_train.shape[1])

    # 3. Final Evaluation and Visualization
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    print(f"\n{'Method':<15} | {'Train Acc':<10} | {'Test Acc':<10} | {'Weights (w1, w2, ...)'}")
    print("-" * 90)

    for i, (name, model) in enumerate(results.items()):
        with torch.no_grad():
            tr_acc = ((model(X_train) > 0.5).float() == y_train).float().mean().item()
            ts_acc = ((model(X_test) > 0.5).float() == y_test).float().mean().item()

            # Extract weights directly from the model
            # For SimpleNeuron, it's model.linear.weight
            # For HiddenLayer, we look at the first layer's weights
            if model_type == "simple" or name == "Abudi MDL (GA)":
                w = model.linear.weight.detach().numpy().flatten()
            else:
                # Average magnitude of weights for each input dimension across all hidden neurons
                w = model.hidden.weight.detach().abs().mean(dim=0).numpy()

        # Format weights for clean printing (3 decimal places)
        w_str = ", ".join([f"{val:.3f}" for val in w])
        print(f"{name:<15} | {tr_acc:<10.2%} | {ts_acc:<10.2%} | [{w_str}]")

        plot_decision_boundary(model, X_train, y_train, name, axes[i])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()