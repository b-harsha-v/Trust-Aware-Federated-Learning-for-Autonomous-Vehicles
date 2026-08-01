import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def stable_sigmoid(z):
    """
    Computes a numerically stable sigmoid function to prevent overflow.
    """
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

class LogisticRegressionSGD:
    """
    Custom Logistic Regression model trained using Stochastic Gradient Descent (SGD)
    to facilitate direct parameter extraction and aggregation.
    """
    def __init__(self, num_features=10):
        self.weights = np.zeros(num_features)
        self.bias = 0.0

    def fit_local(self, X, y, lr=0.1, epochs=1, batch_size=64):
        """
        Runs local training epochs using mini-batch SGD.
        Modifies weights and bias in-place.
        """
        m, n = X.shape
        if m == 0:
            return
            
        for epoch in range(epochs):
            # Shuffle indices for SGD
            indices = np.arange(m)
            np.random.shuffle(indices)
            X_sh = X[indices]
            y_sh = y[indices]
            
            for i in range(0, m, batch_size):
                xb = X_sh[i:i+batch_size]
                yb = y_sh[i:i+batch_size]
                
                # Forward pass
                z = np.dot(xb, self.weights) + self.bias
                y_pred = stable_sigmoid(z)
                
                # Compute gradients (derivative of Binary Cross-Entropy loss)
                dw = np.dot(xb.T, (y_pred - yb)) / len(yb)
                db = np.sum(y_pred - yb) / len(yb)
                
                # Gradient updates
                self.weights -= lr * dw
                self.bias -= lr * db

    def predict_proba(self, X):
        z = np.dot(X, self.weights) + self.bias
        return stable_sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class FLClient:
    """
    Represents a single Connected and Autonomous Vehicle (CAV) client.
    """
    def __init__(self, client_id, X_train, y_train, X_test, y_test, 
                 is_attacker=False, attack_type=None):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        
        # Attacker/Adversary settings
        self.is_attacker = is_attacker
        self.attack_type = attack_type  # 'noise', 'sign_flip', or 'label_flip'
        
        # Local model
        self.model = LogisticRegressionSGD(num_features=X_train.shape[1])
        
    def update_local_model(self, global_weights, global_bias):
        """
        Synchronizes local model weights with the global server model.
        """
        self.model.weights = global_weights.copy()
        self.model.bias = global_bias

    def train(self, lr=0.1, epochs=1, batch_size=64):
        """
        Performs local training. Supports adversarial behaviors.
        """
        X = self.X_train
        y = self.y_train.copy()
        
        # 1. Label Flipping Attack: Attackers modify training labels
        if self.is_attacker and self.attack_type == 'label_flip':
            y = 1 - y  # Flip 0 to 1 and 1 to 0
            
        # Fit local model
        self.model.fit_local(X, y, lr=lr, epochs=epochs, batch_size=batch_size)

    def get_parameters(self):
        """
        Returns parameters (weights, bias) and the sample count.
        Injects poisoned updates if the client is an attacker.
        """
        weights = self.model.weights.copy()
        bias = self.model.bias
        sample_count = len(self.y_train)
        
        if self.is_attacker:
            if self.attack_type == 'noise':
                # Generate random weights/bias
                weights = np.random.normal(0, 1.0, size=len(weights))
                bias = float(np.random.normal(0, 1.0))
            elif self.attack_type == 'sign_flip':
                # Reverse sign of the actual parameters to push global model in opposite direction
                weights = -weights
                bias = -bias
                
        return weights, bias, sample_count

    def evaluate(self, threshold=0.5):
        """
        Evaluates the local model on the client's local test split.
        """
        if len(self.y_test) == 0:
            return {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
            
        y_pred = self.model.predict(self.X_test, threshold=threshold)
        
        # Calculate metrics
        acc = accuracy_score(self.y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            self.y_test, y_pred, labels=[1], average='binary', zero_division=0
        )
        
        return {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1)
        }


class FLServer:
    """
    Coordinates global parameter aggregation (FedAvg) and evaluation.
    """
    def __init__(self, num_features=10, global_test_X=None, global_test_y=None):
        self.global_weights = np.zeros(num_features)
        self.global_bias = 0.0
        
        # Server-held test dataset (combined from all clients or independent validation)
        self.global_test_X = global_test_X
        self.global_test_y = global_test_y
        
    def aggregate_fedavg(self, client_updates):
        """
        Performs FedAvg aggregation.
        client_updates: List of tuples (weights, bias, sample_count)
        """
        if not client_updates:
            return
            
        total_samples = sum(update[2] for update in client_updates)
        if total_samples == 0:
            return
            
        # Initialize accumulated parameters
        new_weights = np.zeros_like(self.global_weights)
        new_bias = 0.0
        
        for weights, bias, sample_count in client_updates:
            weight_ratio = sample_count / total_samples
            new_weights += weights * weight_ratio
            new_bias += bias * weight_ratio
            
        self.global_weights = new_weights
        self.global_bias = new_bias

    def evaluate_global(self, threshold=0.5):
        """
        Evaluates the global model on the server test dataset.
        Returns detailed evaluation metrics.
        """
        if self.global_test_X is None or self.global_test_y is None:
            return {}
            
        # Predict on global test set
        z = np.dot(self.global_test_X, self.global_weights) + self.global_bias
        y_prob = stable_sigmoid(z)
        y_pred = (y_prob >= threshold).astype(int)
        
        acc = accuracy_score(self.global_test_y, y_pred)
        
        # Precision, recall, and f1 for both normal (0) and spoofed (1)
        prec_normal, rec_normal, f1_normal, _ = precision_recall_fscore_support(
            self.global_test_y, y_pred, labels=[0], average='binary', zero_division=0
        )
        prec_spoofed, rec_spoofed, f1_spoofed, _ = precision_recall_fscore_support(
            self.global_test_y, y_pred, labels=[1], average='binary', zero_division=0
        )
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(self.global_test_y, y_pred, labels=[0, 1]).ravel()
        
        return {
            "accuracy": float(acc),
            "normal": {
                "precision": float(prec_normal),
                "recall": float(rec_normal),
                "f1": float(f1_normal)
            },
            "spoofed": {
                "precision": float(prec_spoofed),
                "recall": float(rec_spoofed),
                "f1": float(f1_spoofed)
            },
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            }
        }
