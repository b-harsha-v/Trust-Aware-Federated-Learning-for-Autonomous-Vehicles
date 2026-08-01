# Federated Learning GPS Spoofing Detection

A Privacy-Preserving Federated Learning (FL) Intrusion Detection System (IDS) designed to protect Connected and Autonomous Vehicles (CAVs) against AI-enabled GPS spoofing attacks. 

This project implements a decentralized learning framework where vehicles train a lightweight Logistic Regression model locally using Stochastic Gradient Descent (SGD). The parameters are aggregated at a central server using the **FedAvg** algorithm. Additionally, this repository incorporates a custom **Trust-Score based FedAvg** defense mechanism to mitigate Byzantine model poisoning attacks (e.g., sign-flipping).

---

## 🚀 Key Features

*   **Privacy-Preserving**: Raw GPS data is retained locally on each vehicle node; only model parameters (weights and biases) are shared.
*   **Geospatial Feature Engineering**: Utilizes the Haversine formula to compute consecutive GPS log increments (`Delta Distance`) to catch spoofing anomalies.
*   **Custom FL Engine**: Built from scratch using NumPy to handle transparent weight collection, parameter manipulation, and server-side aggregation.
*   **Adversarial & Attack Simulation**: Simulates model poisoning attacks (Random Noise, Gradient Sign-Flipping, and Label-Flipping) to evaluate system robustness.
*   **Trust-Score FedAvg Defense**: An adaptive reputation scoring framework that evaluates client parameter quality, dynamically weighting honest clients and blacklisting adversaries.
*   **Interactive UI Dashboard**: Built with a FastAPI backend and Chart.js frontend showing convergence plots, real-time confusion matrices, and fleet status monitoring.

---

## 📊 Performance & Achievements

Evaluated on the **AV-GPS-Dataset-1** (62,042 records, 44 features) with a $K=10$ client fleet:

*   **Baseline (0% Attackers)**: Achieved **97.33% detection accuracy**, **99.91% spoofing precision** (almost zero false alarms), and **89.57% recall** (catch rate) within 5 rounds.
*   **No Defense (40% Sign-Flip Attackers)**: System suffered **complete model collapse** with accuracy dropping to **10.72%** (signs of weights inverted).
*   **With Trust-Score Defense (40% Sign-Flip Attackers)**: Trust scoring successfully identified all 4 compromised nodes, blacklisted them, and restored global accuracy back to **97.33%**.

---

## 📂 Project Structure

```
FL_AV_Dataset/
│
├── data/
│   └── AV-GPS-Dataset-1.csv     # Target GPS Spoofing dataset (62k entries)
│
├── static/
│   ├── index.html               # Sleek dark glassmorphism dashboard UI
│   ├── style.css                # Glowing animations & styling variables
│   └── main.js                  # Frontend controller & Chart.js plots
│
├── data_preprocessor.py         # Data loading, cleaning, and partitioning utilities
├── fl_core.py                   # Custom LR model, Client node, and Server classes
├── app.py                       # FastAPI backend server endpoints
├── run.py                       # Bootstrapper (auto-installs requirements & runs server)
└── README.md                    # Project documentation
```

---

## 🛠️ Mathematical Flow

### 1. Geospatial Distance (Haversine formula)
$$\Delta d = 2r \cdot \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$
*Where $r \approx 6,371,000 \text{ m}$ (Earth's radius), $\phi$ is Latitude, and $\lambda$ is Longitude.*

### 2. Client Training (Sigmoid & SGD)
$$\hat{y} = \frac{1}{1 + e^{-(\theta^T x + b)}}$$
The model computes local parameter updates iteratively via mini-batch SGD:
$$\theta_k \leftarrow \theta_k - \eta \nabla_{\theta} L_k$$
$$b_k \leftarrow b_k - \eta \nabla_{b} L_k$$

### 3. Server Aggregation (Trust-Score FedAvg)
Updates trust scores $T_k \in [0, 1]$ based on validation validation performance:
$$T_k \leftarrow \beta \cdot T_k + (1 - \beta) \cdot S_k \quad (\text{where } \beta = 0.8)$$
Filters out untrusted clients ($T_k < 0.3$) and aggregates the remaining updates:
$$\theta_{\text{global}} = \sum_{k} \frac{m_k T_k}{\sum_i m_i T_i} \theta_k$$

---

## ⚙️ Setup and Installation

### Prerequisites
Make sure you have Python 3.8+ installed.

### 1. Clone your repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Run the Interactive Dashboard
The bootstrapper script automatically checks for and installs all dependencies (`fastapi`, `uvicorn`, `scikit-learn`, `aiofiles`, `numpy`, `pandas`) and launches the UI:
```bash
python run.py
```
Open **`http://127.0.0.1:8000`** in your browser.

### 3. Run the Jupyter Notebook Simulation
To run the cell-by-cell notebook simulation:
1. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
2. Create a new notebook and run the code cells to train, evaluate, and plot the 0%, 30%, and 40% attacker scenarios compared with the Trust defense.
