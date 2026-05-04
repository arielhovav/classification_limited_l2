# import torch
# import torch.nn as nn
# import numpy as np
# import random
# from mdl_utils import get_mdl_weight_bits
#
#
# class SchmidhuberNet(nn.Module):
#     """Architecture: 2 inputs -> 20 hidden units -> 1 output"""
#     def __init__(self):
#         super().__init__()
#         self.hidden = nn.Linear(2, 20)
#         self.output = nn.Linear(20, 1)
#
#     def forward(self, x):
#         x = torch.sigmoid(self.hidden(x))
#         x = torch.sigmoid(self.output(x))
#         return x
#
#     def apply_constraints(self, t=0.0001):
#         """Applies weight constraints from the paper: range [-30, 30] and precision t."""
#         with torch.no_grad():
#             for param in self.parameters():
#                 # 1. Bounded range [-30, 30]
#                 param.clamp_(-30, 30)
#                 # 2. Limited precision (rounding)
#                 param.copy_(torch.round(param / t) * t)
#
#
# class SimpleNeuron(nn.Module):
#     """Standard PyTorch Neuron for Gradient Descent baselines."""
#
#     def __init__(self):
#         super().__init__()
#         self.linear = nn.Linear(2, 1)
#
#     def forward(self, x):
#         return torch.sigmoid(self.linear(x))
#
#
# class MDLGeneticAlgorithm:
#     """
#     Genetic Algorithm based on the Nour-Lan (2022) implementation.
#     Features: Tournament Selection with MDL tie-breaking, Elitism,
#     and Multi-resolution Mutations (Pruning, Coarse, and Fine).
#     """
#
#     def __init__(self, X, y, pop_size=100, t_size=5, elite_ratio=0.1):
#         # Convert tensors to numpy for faster arithmetic operations
#         self.X = X.numpy() if torch.is_tensor(X) else X
#         self.y = y.numpy().flatten() if torch.is_tensor(y) else y.flatten()
#
#         self.pop_size = pop_size
#         self.t_size = t_size
#         self.elite_ratio = elite_ratio
#
#         # Initialize population: Each individual is a vector [w1, w2, bias]
#         # Initial range is [-5, 5] to allow broad exploration
#         self.population = [np.random.uniform(-5, 5, 3) for _ in range(pop_size)]
#
#     def calc_mdl_details(self, weights):
#         """
#         Calculates the two components of MDL:
#         1. |D:G| - Data encoding length (Log-likelihood error in bits)
#         2. |G|   - Grammar/Model encoding length (Complexity of weights in bits)
#         """
#         w1, w2, b = weights
#
#         # Forward pass: Linear combination followed by Sigmoid
#         logits = self.X[:, 0] * w1 + self.X[:, 1] * w2 + b
#         probs = np.clip(1 / (1 + np.exp(-logits)), 1e-10, 1 - 1e-10)
#
#         # Calculate Data Bits using Binary Cross Entropy in base 2
#         data_bits = -np.sum(self.y * np.log2(probs) + (1 - self.y) * np.log2(1 - probs))
#
#         # Calculate Model Bits using the external MDL utility function
#         model_bits = sum(get_mdl_weight_bits(w) for w in weights)
#
#         return data_bits, model_bits
#
#     def calc_mdl_score(self, weights):
#         """Returns the total MDL score (Fitness). Lower is better."""
#         d_bits, m_bits = self.calc_mdl_details(weights)
#         return d_bits + m_bits
#
#     def _tournament_selection(self):
#         """
#         Nour-Lan Selection Logic:
#         1. Pick 't' random individuals.
#         2. The winner is the one with the lowest Total MDL.
#         3. TIE-BREAKER: If MDL is equal, the individual with lower |G| (Simpler Model) wins.
#         """
#         idxs = random.sample(range(self.pop_size), self.t_size)
#
#         participants = []
#         for i in idxs:
#             d_bits, m_bits = self.calc_mdl_details(self.population[i])
#             participants.append({
#                 'idx': i,
#                 'total': d_bits + m_bits,
#                 'grammar': m_bits
#             })
#
#         # Sort by Total MDL primarily, and Grammar Length secondarily
#         sorted_p = sorted(participants, key=lambda x: (x['total'], x['grammar']))
#
#         # Return (winner_index, loser_index)
#         return sorted_p[0]['idx'], sorted_p[-1]['idx']
#
#     def mutate(self, weights):
#         """
#         Multi-resolution mutation:
#         - Pruning (15%): Sets a weight to exactly 0 to minimize MDL.
#         - Coarse (25%): Large jumps to explore new regions of the space.
#         - Fine (60%): Small adjustments for precise decision boundary positioning.
#         """
#         child = weights.copy()
#         mutate_idx = random.randint(0, 2)  # Pick one: w1, w2, or bias
#         r = random.random()
#
#         if r < 0.15:
#             # Absolute Zero: The MDL "shortcut"
#             child[mutate_idx] = 0.0
#         elif r < 0.40:
#             # Coarse search: Standard deviation of 0.5
#             child[mutate_idx] += np.random.normal(0, 0.5)
#         else:
#             # Fine tuning: Standard deviation of 0.01 (Precision level)
#             child[mutate_idx] += np.random.normal(0, 0.01)
#
#         return child
#
#     def evolve(self, generations=500):
#         """Main evolution loop."""
#         print(f"Starting Evolution: Population={self.pop_size}, Elitism={self.elite_ratio}")
#
#         for gen in range(generations):
#             # Identify Elite indices: Top % of the population that we protect from replacement
#             # Sorting the entire population to find the best scores
#             pop_scores = [self.calc_mdl_score(p) for p in self.population]
#             num_elite = max(1, int(self.pop_size * self.elite_ratio))
#             elite_idxs = set(np.argsort(pop_scores)[:num_elite])
#
#             for _ in range(self.pop_size):
#                 winner_idx, loser_idx = self._tournament_selection()
#
#                 # Elitism Rule: Do not overwrite a 'loser' if they are currently an Elite,
#                 # unless the new offspring actually performs better (rare during mid-gen).
#                 if loser_idx in elite_idxs:
#                     continue
#
#                 # Create offspring from winner and apply mutation
#                 parent = self.population[winner_idx]
#                 child = self.mutate(parent)
#
#                 # Replace the loser in the population
#                 self.population[loser_idx] = child
#
#             # Periodic Logging
#             if gen == 0 or (gen + 1) % 10 == 0:
#                 best_idx = np.argmin([self.calc_mdl_score(p) for p in self.population])
#                 best_weights = self.population[best_idx]
#                 d, m = self.calc_mdl_details(best_weights)
#                 print(
#                     f"Gen {gen + 1:3} | MDL: {d + m:8.2f} | D:G (Error): {d:8.2f} | G (Complexity): {m:6.2f} | w2: {best_weights[1]:.4f}")
#
#         # Return the champion of the final generation
#         final_best_idx = np.argmin([self.calc_mdl_score(p) for p in self.population])
#         return self.population[final_best_idx]
#
# def evaluate_any_model(weights, X_test, y_test):
#     """
#     Unified evaluation for weights [w1, w2, b].
#     Expects weights as a tuple or list.
#     """
#     # Extract weights
#     w1, w2, b = weights
#
#     # Convert tensors to numpy if they aren't already
#     X_np = X_test.numpy() if torch.is_tensor(X_test) else X_test
#     y_np = y_test.numpy().flatten() if torch.is_tensor(y_test) else y_test.flatten()
#
#     # Calculate probabilities
#     logits = X_np[:, 0] * w1 + X_np[:, 1] * w2 + b
#     probs = 1 / (1 + np.exp(-logits))
#
#     # Calculate accuracy
#     acc = np.mean((probs > 0.5) == y_np)
#     return acc
#

import torch
import torch.nn as nn
import numpy as np
import random
from mdl_utils import get_mdl_weight_bits


class SimpleNeuron(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1, bias=False)
    def forward(self, x):
        return torch.sigmoid(self.linear(x))


class HiddenLayerNet(nn.Module):
    def __init__(self, in_features, hidden_size=20):
        super().__init__()
        self.hidden = nn.Linear(in_features, hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, 1)
    def forward(self, x):
        # Hidden layer uses sigmoid to allow non-linear "features" [cite: 292]
        x = torch.sigmoid(self.hidden(x))
        return torch.sigmoid(self.output(x))


class MDLGeneticAlgorithm:
    def __init__(self, X, y, pop_size=150):
        self.X = X.numpy() if torch.is_tensor(X) else X
        self.y = y.numpy().flatten() if torch.is_tensor(y) else y.flatten()
        self.pop_size = pop_size
        self.num_params = self.X.shape[1] # no bias, then (+ 1)
        self.population = [np.random.uniform(-3, 3, self.num_params) for _ in range(pop_size)]

    def calc_mdl_score(self, weights):
        # ws, b = weights[:-1], weights[-1]
        ws = weights
        logits = np.dot(self.X, ws) # no bias then (+ b)
        probs = np.clip(1 / (1 + np.exp(-logits)), 1e-10, 1 - 1e-10)
        data_bits = -np.sum(self.y * np.log2(probs) + (1 - self.y) * np.log2(1 - probs))
        model_bits = sum(get_mdl_weight_bits(w) for w in weights)
        return data_bits + model_bits

    def evolve(self, generations=400):
        for gen in range(generations):
            new_pop = []
            for _ in range(self.pop_size):
                idxs = random.sample(range(self.pop_size), 3)
                winner_idx = min(idxs, key=lambda i: self.calc_mdl_score(self.population[i]))
                child = self.population[winner_idx].copy()
                m_idx = random.randint(0, self.num_params - 1)
                r = random.random()
                if r < 0.15: child[m_idx] = 0.0
                elif r < 0.4: child[m_idx] += np.random.normal(0, 0.5)
                else: child[m_idx] += np.random.normal(0, 0.01)
                new_pop.append(child)
            self.population = new_pop
        return min(self.population, key=self.calc_mdl_score)


def evaluate_any_model(weights, X, y):
    # ws, b = weights[:-1], weights[-1]
    ws = weights[:-1]
    X_np = X.numpy() if torch.is_tensor(X) else X
    y_np = y.numpy().flatten() if torch.is_tensor(y) else y.flatten()
    # logits = np.dot(X_np, ws) + b
    logits = np.dot(X_np, ws)
    probs = 1 / (1 + np.exp(-logits))
    return np.mean((probs > 0.5) == y_np)


def get_mdl_nats(model, X, y):
    """Calculates total description length (nats)[cite: 47, 48]."""
    with torch.no_grad():
        outputs = model(X)
        mse = nn.MSELoss()(outputs, y).item()
        # Data misfit cost
        data_cost = 0.5 * len(y) * np.log(mse) if mse > 0 else 0
        # Model complexity cost (Gaussian assumption for weights) [cite: 59]
        model_cost = 0.5 * sum(p.pow(2).sum() for p in model.parameters()).item()
        return data_cost + model_cost