"""
Tests de validation du réseau de neurones NumPy (neural_net.py) :
- Vérification de l'architecture et de l'initialisation de He.
- Vérification des formes en forward() (vecteur 1D et batch 2D).
- Gradient Checking : comparaison des gradients analytiques (backward)
  avec le gradient numérique centré : (L(W + h) - L(W - h)) / (2 * h), h = 1e-5.
- Vérification de l'interface NumPyNNAgent (select_action, train_step, save/load).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ajout de la racine du projet au PYTHONPATH pour importer neural_net
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neural_net import NeuralNetwork, NumPyNNAgent


def _relative_error(grad_ana: np.ndarray, grad_num: np.ndarray) -> float:
    """Calcule l'erreur relative : ||dW_ana - dW_num|| / (||dW_ana|| + ||dW_num||)."""
    norm_diff = np.linalg.norm(grad_ana - grad_num)
    norm_sum = np.linalg.norm(grad_ana) + np.linalg.norm(grad_num)
    if norm_sum == 0.0:
        return 0.0
    return float(norm_diff / norm_sum)


def test_architecture_and_he_init():
    """Vérifie les dimensions des poids/biais et l'initialisation de He."""
    nn = NeuralNetwork(seed=42)

    assert nn.W1.shape == (11, 64)
    assert nn.b1.shape == (64,)
    assert nn.W2.shape == (64, 32)
    assert nn.b2.shape == (32,)
    assert nn.W3.shape == (32, 3)
    assert nn.b3.shape == (3,)

    # Tous les biais doivent être initialisés à zéro
    assert np.all(nn.b1 == 0.0)
    assert np.all(nn.b2 == 0.0)
    assert np.all(nn.b3 == 0.0)


def test_forward_shapes():
    """Vérifie que forward() gère un vecteur (11,) et un batch (B, 11)."""
    nn = NeuralNetwork(seed=42)
    x_single = np.ones(11, dtype=np.float64)
    out_single = nn.forward(x_single)
    assert out_single.shape == (3,)

    x_batch = np.ones((8, 11), dtype=np.float64)
    out_batch = nn.forward(x_batch)
    assert out_batch.shape == (8, 3)
    assert np.allclose(out_batch[0], out_single)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_gradient_checking(batch_size: int):
    """
    Compare chaque gradient analytique (dW1, db1, dW2, db2, dW3, db3)
    au gradient numérique centré avec h = 1e-5.
    Exige une erreur relative strictement inférieure à 1e-5.
    """
    rng = np.random.default_rng(123)
    nn = NeuralNetwork(seed=42)

    # Entrée simulée (états booléens convertis en float) et cibles Bellman
    X = rng.integers(0, 2, size=(batch_size, 11)).astype(np.float64)
    y_target = rng.normal(0.0, 1.0, size=(batch_size, 3))

    # Propagation avant et rétropropagation analytique
    q_pred = nn.forward(X)
    grads_ana = nn.backward(y_target, q_pred=q_pred)

    h = 1e-5
    param_names = ["W1", "b1", "W2", "b2", "W3", "b3"]

    for name in param_names:
        param = getattr(nn, name)
        grad_num = np.zeros_like(param)

        # Parcours de chaque élément du tenseur de paramètres
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig_val = param[idx]

            # L(W + h)
            param[idx] = orig_val + h
            loss_plus = nn.compute_loss(nn.forward(X), y_target)

            # L(W - h)
            param[idx] = orig_val - h
            loss_minus = nn.compute_loss(nn.forward(X), y_target)

            # Restauration de la valeur exacte
            param[idx] = orig_val

            grad_num[idx] = (loss_plus - loss_minus) / (2.0 * h)
            it.iternext()

        grad_ana = grads_ana[f"d{name}"]
        rel_err = _relative_error(grad_ana, grad_num)
        assert rel_err < 1e-5, (
            f"Gradient check échoué pour {name} (batch={batch_size}) : "
            f"erreur relative = {rel_err:.2e} >= 1e-5"
        )


def test_agent_interface_and_persistence(tmp_path):
    """Vérifie select_action, train_step et save/load (.npz) de NumPyNNAgent."""
    agent = NumPyNNAgent(lr=1e-2, gamma=0.9, seed=7)
    state = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1], dtype=bool)
    next_state = np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=bool)

    action = agent.select_action(state, epsilon=0.0)
    assert action in (0, 1, 2)

    loss = agent.train_step(state, action, reward=10.0, next_state=next_state, done=False)
    assert isinstance(loss, float)
    assert loss >= 0.0

    # Sauvegarde et rechargement
    model_path = tmp_path / "weights.npz"
    agent.save(model_path)

    agent_reloaded = NumPyNNAgent(seed=99)
    agent_reloaded.load(model_path)

    q_orig = agent.network.forward(state)
    q_loaded = agent_reloaded.network.forward(state)
    assert np.allclose(q_orig, q_loaded)