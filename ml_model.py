"""
ML Placement Model
Trains a Gradient Boosting Regressor to predict optimal node placement.
Now includes a 6th feature: risk (node degradation/failure risk score).
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class MLPlacementModel:
    EXPECTED_FEATURES = 6  # latency, cpu, storage_used, free_storage, file_size, risk

    def __init__(self, model_path='placement_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.is_trained = False
        self.training_metrics = {}

        if os.path.exists(model_path):
            self.load()

    def generate_training_data(self, n_samples=5000):
        """
        Features: [latency_ms, cpu_load_pct, storage_used_pct, free_storage_gb, file_size_mb, risk]
        Target:   placement_score (lower = better)
        """
        np.random.seed(42)

        latency = np.random.uniform(0, 1000, n_samples)
        cpu = np.random.uniform(0, 100, n_samples)
        storage_used = np.random.uniform(0, 100, n_samples)
        free_storage_gb = np.random.uniform(0, 20, n_samples)
        file_size_mb = np.random.uniform(1, 500, n_samples)
        risk = np.random.uniform(0, 1, n_samples)

        L = latency / 1000.0
        C = cpu / 100.0
        U = storage_used / 100.0

        # Ground truth scoring — now includes risk term
        score = 0.35 * L + 0.25 * C + 0.2 * U + 0.2 * risk

        # Penalty: not enough storage (need 20% buffer)
        file_size_gb = file_size_mb / 1024.0
        insufficient = (free_storage_gb < file_size_gb * 1.2).astype(float)
        score += insufficient * 5.0

        score += np.random.normal(0, 0.01, n_samples)
        score = np.clip(score, 0, 10)

        X = np.column_stack([latency, cpu, storage_used, free_storage_gb, file_size_mb, risk])
        y = score
        return X, y

    def train(self):
        print("\n" + "=" * 60)
        print("TRAINING ML PLACEMENT MODEL")
        print("=" * 60)

        X, y = self.generate_training_data(n_samples=5000)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"Training samples: {len(X_train)}")
        print(f"Test samples:     {len(X_test)}")

        self.model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        )

        print("\nTraining...")
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        self.training_metrics = {
            'mse': float(mse),
            'r2': float(r2),
            'n_samples': len(X_train),
            'feature_importances': {
                name: float(imp)
                for name, imp in zip(
                    ['latency', 'cpu', 'storage_used', 'free_storage', 'file_size', 'risk'],
                    self.model.feature_importances_
                )
            }
        }

        print(f"\nTraining Complete!")
        print(f"   MSE: {mse:.5f}")
        print(f"   R2:  {r2:.5f}")

        print(f"\nFeature Importances:")
        for name, imp in self.training_metrics['feature_importances'].items():
            bar = '#' * int(imp * 40)
            print(f"   {name:15s} {imp:.3f} {bar}")

        self.is_trained = True
        self.save()
        print(f"\nModel saved to {self.model_path}")
        print("=" * 60 + "\n")

    def predict(self, latency, cpu_load, storage_used, free_storage_gb, file_size_mb, risk=0.0):
        """Predict score for a single node. Lower = better."""
        if not self.is_trained:
            self.train()

        X = np.array([[latency, cpu_load, storage_used, free_storage_gb, file_size_mb, risk]])
        return float(self.model.predict(X)[0])

    def select_best_node(self, nodes, file_size_mb):
        """
        nodes: [{'name':..., 'latency':..., 'load':..., 'storage_used_percent':...,
                 'storage_free':..., 'risk':...}, ...]
        """
        if not self.is_trained:
            self.train()

        if not nodes:
            return None

        best_node = None
        best_score = float('inf')
        all_scores = []

        for node in nodes:
            score = self.predict(
                latency=node['latency'],
                cpu_load=node['load'],
                storage_used=node['storage_used_percent'],
                free_storage_gb=node['storage_free'] / (1024 ** 3),
                file_size_mb=file_size_mb,
                risk=node.get('risk', 0.0)
            )
            all_scores.append({'node': node['name'], 'score': score, 'risk': node.get('risk', 0.0)})
            if score < best_score:
                best_score = score
                best_node = node

        return best_node, all_scores

    def save(self):
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'metrics': self.training_metrics
            }, f)

    def load(self):
        try:
            with open(self.model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.training_metrics = data.get('metrics', {})

            # Safety check: old model (5 features) won't match new 6-feature input.
            # Force retrain if feature count doesn't match.
            n_features = getattr(self.model, 'n_features_in_', None)
            if n_features != self.EXPECTED_FEATURES:
                print(f"Model feature count mismatch ({n_features} != {self.EXPECTED_FEATURES}), retraining...")
                self.is_trained = False
                return

            self.is_trained = True
            print(f"ML model loaded from {self.model_path}")
        except Exception as e:
            print(f"Could not load model: {e}")
            self.is_trained = False


if __name__ == '__main__':
    model = MLPlacementModel()
    model.train()

    print("\nTest Predictions:")
    print("-" * 60)
    tests = [
        (50, 10, 30, 15, 100, 0.1, "Excellent node, low risk"),
        (500, 80, 90, 1, 100, 0.9, "Terrible node, high risk"),
        (100, 20, 50, 10, 100, 0.3, "Good node, some risk"),
        (200, 50, 70, 5, 100, 0.5, "Medium node, medium risk"),
        (100, 20, 50, 0.05, 500, 0.2, "Not enough storage"),
    ]
    for lat, cpu, stu, fs, fsz, risk, desc in tests:
        score = model.predict(lat, cpu, stu, fs, fsz, risk)
        print(f"   {desc:30s} -> Score: {score:.4f}")