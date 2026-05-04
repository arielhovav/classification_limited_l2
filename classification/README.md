# Neural Network Regularization & MDL Experiment
### Investigating noise robustness via MDL Principles

## 1. Overview
This project investigates regularization techniques in classification tasks, specifically evaluating their tendency to "chase noise" versus their ability to generalize.

The core hypothesis being investigated, following **Hinton**, is that standard regularization methods like **L2 (Weight Decay)** can be interpreted as a form of **Minimum Description Length (MDL)** when their weight precision is constrained.

### Theoretical Foundation:
* **L2 as a Bayesian Prior:** Mathematically, L2 regularization is equivalent to assuming a **Gaussian Prior** on the model weights. Since the probability density of this distribution sums to 1, it defines a valid coding space for the model.
* **Discretization & MDL:** By truncating weights to a **finite precision (t)**, we transform the continuous weight space into a discrete set of representable values. This allows the model to be encoded using a finite number of bits.

### Experimental Goal:
While Limited Precision L2 theoretically approximates MDL, we aim to test its practical efficacy in classification. We evaluate whether this specific "coding scheme" (L2 + Truncation) truly prevents noise memorization by comparing four scenarios:
1. **No Regularization:** A baseline for total memorization (Overfitting).
2. **Standard L2:** Testing if magnitude reduction alone is sufficient to ignore noise.
3. **Limited Precision L2:** Our core hypothesis: testing if finite bit-depth prevents noise-chasing.
4. **Abudi's MDL:** A specialized discrete encoding known for structural discovery, serving as the "Gold Standard" for noise-resistant MDL.

---

## 2. Experimental Setup
The experiment generates synthetic data with a defined "signal" and several dimensions of "irrelevant noise":
* **Training Set:** Small sample size (200 points) with **15% label noise** to encourage overfitting.
* **Test Set:** Large sample size (120,000 points) and **clean** (no noise) to measure true generalization.

### Task Options:
#### 1. Linear Separation (x1 > 0)
In this task, the model must discover a single-variable threshold:
* **True Rule:** * If `x1 > 0` → **Class 1** (Positive)
    * If `x1 < 0` → **Class 0** (Negative)
* **Distractors:** Dimension `x2` is generated as random noise.
#### 2. Diagonal Separation (x2 > x1)
A more complex relational task requiring the model to compare two variables:
* **True Rule:** * If `x2 > x1` → **Class 1**
    * If `x2 < x1` → **Class 0**
* **Distractors:** Dimension `x3` is random noise. The model must learn a diagonal boundary (`y = x`) while ignoring the third dimension.

### C. Model Architectures
1. **Simple Neuron:** A single-layer linear unit followed by a Sigmoid activation.
2. **Hidden Layer Network:** A non-linear architecture (20 hidden neurons).

### D. Training Hyperparameters
* **Learning Rate (lr):** `0.1`
* **Weight Precision (t):** `0.00001` (The quantization threshold for Limited L2).
* **Weight decay (wd):** `0.005`
---

## 3. Compared Methodologies
We evaluate four distinct training philosophies:

| Method | Optimization | Regularization | Philosophy |
| :--- | :--- | :--- | :--- |
| **No Reg** | SGD | None | Minimizes training error at any cost (overfits). |
| **Standard L2** | SGD | Weight Decay | Penalizes large weights using a Gaussian prior. |
| **Limited L2** | SGD | Rounding (`t`) | Hybrid: L2 prior with finite bit-depth constraints. |
| **Abudi MDL** | **Genetic** | Bit-Length | Pure MDL: Natural selection for the shortest description. |

---

## 4. Implementation Details

### The MDL Genetic Algorithm (Abudi's Approach)
Since the MDL cost function is non-differentiable (counting discrete bits), we use a **Genetic Algorithm (GA)**:
* **Fitness Function:** `Total Bits = DataBits(Error) + ModelBits(Complexity)`
* **Selection:** Tournament selection (Size 10) to ensure high selection pressure for accuracy within the MDL constraint.
* **Mutation:** Includes a "Pruning" mutation that sets weights to exactly **0.0**, achieving the ultimate MDL shortcut by eliminating irrelevant dimensions.

### Weight Transparency
The project tracks the magnitude of weights for each input dimension. Success is defined by the model's ability to set "Noise Dimensions" (e.g., `w3`) to exactly **0.000**.

---

## 5. File Structure
* `main.py`: Main execution script and UI.
* `models.py`: Neural network architectures and Genetic Algorithm logic.
* `data_utils.py`: Synthetic data generation.
* `visualize.py`: Decision boundary plotting and error visualization.
* `mdl_utils.py`: Discrete bit-length calculation logic.

---

## 6. How to Run
1. Ensure `torch`, `numpy`, and `matplotlib` are installed.
2. Run the main script:
   ```bash
   python main.py