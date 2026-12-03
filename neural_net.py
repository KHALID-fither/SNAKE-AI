"""
Module neural_net.py — Réseau de neurones multicouche (MLP) implémenté
exclusivement avec NumPy pour le projet SNAKE-AI.

Architecture : 11 -> 64 (ReLU) -> 32 (ReLU) -> 3 (linéaire)
Initialisation : He (Kaiming Normal)
Perte : L = 0.5 * sum((y - Q)^2)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np


class NeuralNetwork:
    """
    Perceptron multicouche (MLP) à 2 couches cachées implémenté uniquement avec NumPy.

    Topologie par défaut : 11 -> 64 (ReLU) -> 32 (ReLU) -> 3 (linéaire).
    """

    def __init__(
        self,
        input_dim: int = 11,
        hidden1_dim: int = 64,
        hidden2_dim: int = 32,
        output_dim: int = 3,
        seed: int | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.hidden1_dim = hidden1_dim
        self.hidden2_dim = hidden2_dim
        self.output_dim = output_dim
        self.rng = np.random.default_rng(seed)

        # Initialisation de He : W ~ N(0, sqrt(2 / n_in)), biais b = 0
        # Précision float64 indispensable pour la stabilité de la rétropropagation
        # et la précision du gradient checking centré.
        self.W1: np.ndarray = self.rng.normal(
            0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden1_dim)
        ).astype(np.float64)
        self.b1: np.ndarray = np.zeros(hidden1_dim, dtype=np.float64)

        self.W2: np.ndarray = self.rng.normal(
            0.0, np.sqrt(2.0 / hidden1_dim), size=(hidden1_dim, hidden2_dim)
        ).astype(np.float64)
        self.b2: np.ndarray = np.zeros(hidden2_dim, dtype=np.float64)

        self.W3: np.ndarray = self.rng.normal(
            0.0, np.sqrt(2.0 / hidden2_dim), size=(hidden2_dim, output_dim)
        ).astype(np.float64)
        self.b3: np.ndarray = np.zeros(output_dim, dtype=np.float64)

        # Cache des activations intermédiaires pour la rétropropagation
        self._cache: Dict[str, np.ndarray] = {}

        # Gradients calculés lors du dernier appel à backward()
        self.grads: Dict[str, np.ndarray] = {}

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        """Fonction d'activation ReLU : max(0, z)."""
        return np.maximum(0.0, z)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Propagation avant (vectorisée).

        Paramètres
        ----------
        X : np.ndarray
            Vecteur d'état unique de forme (11,) ou batch de forme (B, 11).

        Retour
        ------
        np.ndarray
            Q-valeurs prédites de forme (3,) si X est 1D, ou (B, 3) si X est 2D.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        is_single = X_arr.ndim == 1
        if is_single:
            X_batch = X_arr.reshape(1, -1)
        elif X_arr.ndim == 2:
            X_batch = X_arr
        else:
            raise ValueError(
                f"X doit être de dimension 1 ou 2, reçu shape={X_arr.shape}."
            )

        if X_batch.shape[1] != self.input_dim:
            raise ValueError(
                f"Dimension d'entrée attendue {self.input_dim}, reçu {X_batch.shape[1]}."
            )

        # Couche 1 : (B, 11) @ (11, 64) + (64,) -> (B, 64)
        Z1 = X_batch @ self.W1 + self.b1
        A1 = self._relu(Z1)

        # Couche 2 : (B, 64) @ (64, 32) + (32,) -> (B, 32)
        Z2 = A1 @ self.W2 + self.b2
        A2 = self._relu(Z2)

        # Couche 3 (sortie linéaire) : (B, 32) @ (32, 3) + (3,) -> (B, 3)
        Z3 = A2 @ self.W3 + self.b3

        # Sauvegarde dans le cache pour backward()
        self._cache = {
            "X": X_batch,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "Z3": Z3,
        }

        return Z3[0] if is_single else Z3

    @staticmethod
    def compute_loss(q_pred: np.ndarray, y_target: np.ndarray) -> float:
        """
        Calcule la perte quadratique : L = 0.5 * sum((y - Q)^2).
        """
        q_arr = np.asarray(q_pred, dtype=np.float64)
        y_arr = np.asarray(y_target, dtype=np.float64)
        return float(0.5 * np.sum((y_arr - q_arr) ** 2))

    def backward(
        self, y_target: np.ndarray, q_pred: np.ndarray | None = None
    ) -> Dict[str, np.ndarray]:
        """
        Rétropropagation analytique par règle de dérivation en chaîne.

        Paramètres
        ----------
        y_target : np.ndarray
            Cibles Bellman de forme (3,) ou (B, 3).
        q_pred : np.ndarray, optionnel
            Prédictions Q. Si None, utilise la sortie Z3 mémorisée lors du dernier forward().

        Retour
        ------
        Dict[str, np.ndarray]
            Dictionnaire contenant dW1, db1, dW2, db2, dW3, db3.
        """
        if not self._cache:
            raise RuntimeError("forward() doit être appelé avant backward().")

        X = self._cache["X"]
        Z1 = self._cache["Z1"]
        A1 = self._cache["A1"]
        Z2 = self._cache["Z2"]
        A2 = self._cache["A2"]
        Z3 = self._cache["Z3"] if q_pred is None else np.asarray(q_pred, dtype=np.float64)

        if Z3.ndim == 1:
            Z3 = Z3.reshape(1, -1)

        y_arr = np.asarray(y_target, dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(1, -1)

        if y_arr.shape != Z3.shape:
            raise ValueError(
                f"Incompatibilité de forme entre y_target {y_arr.shape} et Q {Z3.shape}."
            )

        # Gradient de L = 0.5 * sum((y - Q)^2) par rapport à Z3 (= Q)
        # dL/dZ3 = Q - y  (shape: (B, 3))
        dZ3 = Z3 - y_arr

        # Couche 3 : Z3 = A2 @ W3 + b3
        dW3 = A2.T @ dZ3                     # (32, B) @ (B, 3) -> (32, 3)
        db3 = np.sum(dZ3, axis=0)            # (3,)
        dA2 = dZ3 @ self.W3.T                # (B, 3) @ (3, 32) -> (B, 32)

        # ReLU couche 2
        dZ2 = dA2 * (Z2 > 0.0)               # (B, 32)

        # Couche 2 : Z2 = A1 @ W2 + b2
        dW2 = A1.T @ dZ2                     # (64, B) @ (B, 32) -> (64, 32)
        db2 = np.sum(dZ2, axis=0)            # (32,)
        dA1 = dZ2 @ self.W2.T                # (B, 32) @ (32, 64) -> (B, 64)

        # ReLU couche 1
        dZ1 = dA1 * (Z1 > 0.0)               # (B, 64)

        # Couche 1 : Z1 = X @ W1 + b1
        dW1 = X.T @ dZ1                      # (11, B) @ (B, 64) -> (11, 64)
        db1 = np.sum(dZ1, axis=0)            # (64,)

        self.grads = {
            "dW1": dW1,
            "db1": db1,
            "dW2": dW2,
            "db2": db2,
            "dW3": dW3,
            "db3": db3,
        }
        return self.grads

    def step(self, lr: float) -> None:
        """
        Met à jour les paramètres du réseau par descente de gradient : theta <- theta - lr * d_theta.
        """
        if not self.grads:
            raise RuntimeError("backward() doit être appelé avant step().")

        self.W1 -= lr * self.grads["dW1"]
        self.b1 -= lr * self.grads["db1"]
        self.W2 -= lr * self.grads["dW2"]
        self.b2 -= lr * self.grads["db2"]
        self.W3 -= lr * self.grads["dW3"]
        self.b3 -= lr * self.grads["db3"]

    def get_params(self) -> Dict[str, np.ndarray]:
        """Retourne un dictionnaire des paramètres du réseau."""
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W3": self.W3,
            "b3": self.b3,
        }


class NumPyNNAgent:
    """
    Agent RL basé sur le MLP NumPy, compatible avec l'interface SnakeEnv.
    """

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.9,
        seed: int | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.network = NeuralNetwork(
            input_dim=state_dim,
            hidden1_dim=64,
            hidden2_dim=32,
            output_dim=action_dim,
            seed=seed,
        )

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Sélectionne une action selon la politique epsilon-greedy.

        Paramètres
        ----------
        state : np.ndarray
            Vecteur d'état (11,) fourni par SnakeEnv.
        epsilon : float
            Probabilité d'exploration aléatoire dans [0, 1].

        Retour
        ------
        int
            Action choisie dans {0, 1, 2}.
        """
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.action_dim))

        q_values = self.network.forward(state)
        return int(np.argmax(q_values))

    def train_step(
        self,
        state: np.ndarray,
        action: Union[int, np.ndarray],
        reward: Union[float, np.ndarray],
        next_state: np.ndarray,
        done: Union[bool, np.ndarray],
    ) -> float:
        """
        Effectue une étape d'apprentissage Q-Learning sur une transition ou un batch.

        Cible Bellman : y = r + gamma * max_a' Q(s', a') * (1 - done).
        La perte est calculée uniquement sur les actions exécutées (les autres actions
        ont une cible égale à leur prédiction courante, donc gradient nul).

        Retour
        ------
        float
            Valeur de la perte L = 0.5 * sum((y - Q)^2).
        """
        state_arr = np.asarray(state, dtype=np.float64)
        next_state_arr = np.asarray(next_state, dtype=np.float64)

        if state_arr.ndim == 1:
            state_arr = state_arr.reshape(1, -1)
        if next_state_arr.ndim == 1:
            next_state_arr = next_state_arr.reshape(1, -1)

        batch_size = state_arr.shape[0]
        action_arr = np.asarray(action, dtype=np.int64).reshape(batch_size)
        reward_arr = np.asarray(reward, dtype=np.float64).reshape(batch_size)
        done_arr = np.asarray(done, dtype=np.float64).reshape(batch_size)

        # Calcul des Q-values de l'état suivant s' (avant forward(s) pour préserver le cache)
        q_next = self.network.forward(next_state_arr)
        max_q_next = np.max(q_next, axis=1)

        # Cible de Bellman : y = r + gamma * max_a' Q(s', a') si non terminal
        bellman_targets = reward_arr + self.gamma * max_q_next * (1.0 - done_arr)

        # Propagation avant sur l'état courant s (met à jour self.network._cache)
        q_current = self.network.forward(state_arr)

        # Construction du tenseur cible : seule l'action prise génère une erreur
        y_target = q_current.copy()
        y_target[np.arange(batch_size), action_arr] = bellman_targets

        # Calcul de la perte, rétropropagation et mise à jour des poids
        loss = self.network.compute_loss(q_current, y_target)
        self.network.backward(y_target, q_pred=q_current)
        self.network.step(self.lr)

        return loss

    def save(self, path: Union[str, Path]) -> None:
        """Sauvegarde les poids du réseau au format .npz."""
        path_str = str(path)
        if not path_str.endswith(".npz"):
            path_str += ".npz"
        np.savez(path_str, **self.network.get_params())

    def load(self, path: Union[str, Path]) -> None:
        """Charge les poids du réseau depuis un fichier .npz."""
        with np.load(path) as data:
            self.network.W1 = data["W1"].astype(np.float64)
            self.network.b1 = data["b1"].astype(np.float64)
            self.network.W2 = data["W2"].astype(np.float64)
            self.network.b2 = data["b2"].astype(np.float64)
            self.network.W3 = data["W3"].astype(np.float64)
            self.network.b3 = data["b3"].astype(np.float64)