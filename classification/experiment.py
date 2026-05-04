import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from models import SimpleNeuron, MDLGeneticAlgorithm


def get_weights(model_or_list):
    """Helper to extract (w1, w2, b) from any model type."""
    if isinstance(model_or_list, (list, torch.Tensor, np.ndarray)):
        return tuple(model_or_list)
    else:
        w = model_or_list.linear.weight.detach().numpy()[0]
        b = model_or_list.linear.bias.detach().item()
        return (float(w[0]), float(w[1]), float(b))


def run_all_trainings(X_train, y_train):
    results = {}

    # 1. No Reg
    m_none = SimpleNeuron()
    opt = optim.SGD(m_none.parameters(), lr=0.1)
    for _ in range(1000):
        opt.zero_grad(); nn.BCELoss()(m_none(X_train), y_train).backward(); opt.step()
    results["No Reg"] = get_weights(m_none)

    # 2. Standard L2
    m_l2 = SimpleNeuron()
    opt = optim.SGD(m_l2.parameters(), lr=0.1, weight_decay=0.01)
    for _ in range(1000):
        opt.zero_grad(); nn.BCELoss()(m_l2(X_train), y_train).backward(); opt.step()
    results["Standard L2"] = get_weights(m_l2)

    # 3. Limited L2
    m_lim = SimpleNeuron()
    opt = optim.SGD(m_lim.parameters(), lr=0.1, weight_decay=0.01)
    t = 0.00001
    for _ in range(1000):
        opt.zero_grad(); nn.BCELoss()(m_lim(X_train), y_train).backward(); opt.step()
        with torch.no_grad():
            for p in m_lim.parameters(): p.copy_(torch.round(p / t) * t)
    results[f"Limited L2 (t={t})"] = get_weights(m_lim)

    # 4. MDL GA
    # ga = MDLGeneticAlgorithm(X_train, y_train, pop_size=200)
    # results["MDL Genetic"] = ga.evolve(generations=600)

    return results

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from models import SchmidhuberNet
#
#
# def run_all_trainings(X_train, y_train, epochs=10000):
#     results = {}
#
#     # --- 1. No Regularization ---
#     print("Training: No Reg (2-20-1)...")
#     m_none = SchmidhuberNet()
#     optimizer = optim.SGD(m_none.parameters(), lr=0.1)
#     criterion = nn.BCELoss()
#
#     for i in range(epochs):
#         optimizer.zero_grad()
#         loss = criterion(m_none(X_train), y_train)
#         loss.backward()
#         optimizer.step()
#     results["No Reg"] = m_none
#
#     # --- 2. Standard L2 ---
#     print("Training: Standard L2 (2-20-1)...")
#     m_l2 = SchmidhuberNet()
#     optimizer = optim.SGD(m_l2.parameters(), lr=0.1, weight_decay=0.01)
#
#     for i in range(epochs):
#         optimizer.zero_grad()
#         loss = criterion(m_l2(X_train), y_train)
#         loss.backward()
#         optimizer.step()
#     results["Standard L2"] = m_l2
#
#     # --- 3. Limited L2 (t-precision) ---
#     print("Training: Limited L2 (2-20-1)...")
#     m_lim = SchmidhuberNet()
#     optimizer = optim.SGD(m_lim.parameters(), lr=0.1, weight_decay=0.01)
#     t = 0.0001  # The precision from the paper
#
#     for i in range(epochs):
#         optimizer.zero_grad()
#         loss = criterion(m_lim(X_train), y_train)
#         loss.backward()
#         optimizer.step()
#
#         # The Bounded Precision step (ONLY for this model)
#         with torch.no_grad():
#             for param in m_lim.parameters():
#                 param.copy_(torch.round(param / t) * t)
#
#     results[f"Limited L2 (t={t})"] = m_lim
#
#     return results