import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Fixed seed for reproducibility [cite: 7]
np.random.seed(42)
torch.manual_seed(42)


# --- 1. Data Generation ---
def generate_overfit_data(n_train=25, n_test=500):
    """
    Generates a small dataset with 2 signal dimensions and 5 noise dimensions.
    Includes 15% label noise to encourage overfitting[cite: 12].
    """
    X = np.random.uniform(-2, 2, (n_train + n_test, 7))
    # Base rule: x2 > x1
    y = (X[:, 1] > X[:, 0]).astype(float).reshape(-1, 1)

    # Add label noise to training set only [cite: 12]
    flip = np.random.choice(n_train, int(n_train * 0.2), replace=False)
    y[flip] = 1 - y[flip]

    return torch.FloatTensor(X[:n_train]), torch.FloatTensor(y[:n_train]), \
           torch.FloatTensor(X[n_train:]), torch.FloatTensor(y[n_train:])


# --- 2. Network Architecture (7-6-1) ---
class TransparencyNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 7 inputs (2 signal + 5 noise), 6 hidden neurons [cite: 222]
        self.hidden = nn.Linear(7, 6)
        self.output = nn.Linear(6, 1)

    def forward(self, x):
        # Sigmoid activation allows for non-linear decision boundaries [cite: 8]
        x = torch.sigmoid(self.hidden(x))
        return torch.sigmoid(self.output(x))


# --- 3. MDL Cost Calculation (Nats) ---
def calculate_mdl_cost(model, X, y):
    """
    Calculates total description length according to Hinton's paper[cite: 25, 80].
    Cost = Data Misfit + Model Complexity
    """
    with torch.no_grad():
        outputs = model(X)
        # Data misfit cost based on squared error [cite: 42, 53]
        mse = nn.MSELoss()(outputs, y).item()
        data_cost = 0.5 * len(y) * np.log(mse) if mse > 0 else 0

        # Model cost based on Gaussian prior (Weight Decay) [cite: 56, 59]
        model_cost = 0.5 * sum(p.pow(2).sum() for p in model.parameters()).item()

        return data_cost + model_cost


# --- 4. Training and Evaluation Loop ---
def train_and_eval(X_train, y_train, X_test, y_test, mode="none", precision=0.001):
    model = TransparencyNet()
    # High LR to push weights and encourage overfitting [cite: 7, 77]
    lr = 0.5
    # Weight Decay acts as a simple MDL penalty
    wd = 0.05 if mode != "none" else 0
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=wd)

    for epoch in range(5000):
        optimizer.zero_grad()
        loss = nn.BCELoss()(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        # Mode: Limited Precision - Rounding weights every step [cite: 18, 38, 69]
        if mode == "limited":
            with torch.no_grad():
                for p in model.parameters():
                    p.copy_(torch.round(p / precision) * precision)

    # Final metrics calculation
    with torch.no_grad():
        train_acc = ((model(X_train) > 0.5).float() == y_train).float().mean().item()
        test_acc = ((model(X_test) > 0.5).float() == y_test).float().mean().item()
        mdl_nats = calculate_mdl_cost(model, X_train, y_train)

    return model, train_acc, test_acc, mdl_nats


# --- 5. Run Experiment and Print Results ---
X_tr, y_tr, X_ts, y_ts = generate_overfit_data()
modes = ["none", "l2", "limited"]

print("Starting Experiment: Transparency, MDL, and Weight Inspection\n")

for m in modes:
    model, tr, ts, nats = train_and_eval(X_tr, y_tr, X_ts, y_ts, mode=m)

    print(f"=== MODE: {m.upper()} ===")
    print(f"Train Acc: {tr:.2%} | Test Acc: {ts:.2%} | MDL Cost: {nats:.2f} nats")

    # Print Hidden Layer Weights
    print("Hidden Layer Weights (Cols: x1, x2 [Signal] | x3-x7 [Noise]):")
    weights = model.hidden.weight.detach().numpy()
    for i, row in enumerate(weights):
        # Format weights for readability
        formatted_row = [f"{w:+.3f}" for w in row]
        print(f" Neuron {i}: {formatted_row}")

    # Print Output Weights to see neuron combination
    out_w = model.output.weight.detach().numpy()[0]
    formatted_out = [f"{w:+.3f}" for w in out_w]
    print(f" Output Weights (from 6 neurons): {formatted_out}")
    print("-" * 80)