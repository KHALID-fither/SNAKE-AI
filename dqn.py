"""
Module DQN (Deep Q-Network) pour le projet SNAKE-AI.

Implémente le réseau QNetwork, la mémoire circulaire ReplayBuffer et l'agent
DQNAgent avec Target Network et politique epsilon-greedy sous PyTorch.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random
from typing import Deque, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


StateType = Union[np.ndarray, list[bool], list[float], tuple[float, ...]]
Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class QNetwork(nn.Module):
    """Réseau de neurones approximant les valeurs Q(s, a) pour Snake."""

    def __init__(self, state_dim: int = 11, action_dim: int = 3) -> None:
        """Initialise la topologie 11 -> 64 (ReLU) -> 32 (ReLU) -> 3 (linéaire)."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propage un état ou un batch d'états et retourne les Q-values."""
        return self.net(x)


class ReplayBuffer:
    """Mémoire circulaire d'expérience (Experience Replay) pour DQN."""

    def __init__(self, capacity: int = 100_000) -> None:
        """Initialise le buffer circulaire avec une capacité maximale donnée."""
        if capacity <= 0:
            raise ValueError("La capacité du ReplayBuffer doit être strictement positive.")
        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: StateType,
        action: int,
        reward: float,
        next_state: StateType,
        done: bool,
    ) -> None:
        """Ajoute une transition (s, a, r, s', done) dans la mémoire circulaire."""
        state_arr = np.asarray(state, dtype=np.float32)
        next_state_arr = np.asarray(next_state, dtype=np.float32)
        self.buffer.append(
            (state_arr, int(action), float(reward), next_state_arr, bool(done))
        )

    def sample(
        self, batch_size: int = 64
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Échantillonne aléatoirement un mini-batch de transitions."""
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Impossible d'échantillonner {batch_size} transitions "
                f"(disponibles : {len(self.buffer)})."
            )
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        """Retourne le nombre actuel de transitions stockées."""
        return len(self.buffer)


class DQNAgent:
    """Agent Deep Q-Network avec Experience Replay et Target Network."""

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_capacity: int = 100_000,
        batch_size: int = 64,
        target_update_freq: int = 1_000,
        device: Optional[str] = None,
    ) -> None:
        """Initialise les réseaux policy_net/target_net, l'optimiseur et le buffer."""
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Réseau principal et réseau cible initialisés avec les mêmes poids
        self.policy_net = QNetwork(state_dim=state_dim, action_dim=action_dim).to(self.device)
        self.target_net = QNetwork(state_dim=state_dim, action_dim=action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        self.learn_step_counter = 0

    def select_action(self, state: StateType, epsilon: float = 0.0) -> int:
        """Sélectionne une action (0, 1 ou 2) selon la politique epsilon-greedy."""
        if random.random() < epsilon:
            return random.randrange(self.action_dim)

        state_tensor = torch.as_tensor(
            np.asarray(state, dtype=np.float32), dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def store_transition(
        self,
        state: StateType,
        action: int,
        reward: float,
        next_state: StateType,
        done: bool,
    ) -> None:
        """Enregistre une transition dans le ReplayBuffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def sync_target_network(self) -> None:
        """Copie les poids de policy_net vers target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def train_step(self) -> Optional[float]:
        """Effectue un pas de descente de gradient sur un mini-batch.

        Retourne la valeur de la loss (float) ou None si le buffer contient
        moins de `batch_size` transitions.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states_np, actions_np, rewards_np, next_states_np, dones_np = (
            self.replay_buffer.sample(self.batch_size)
        )

        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)

        # Q_policy(s, a) pour les actions effectivement jouées
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Cible de Bellman : y = r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q_max * (1.0 - dones)

        loss = self.criterion(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.sync_target_network()

        return float(loss.item())

    def save(self, path: Union[str, Path]) -> None:
        """Sauvegarde les poids et l'état de l'agent sur disque."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net_state_dict": self.policy_net.state_dict(),
                "target_net_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "learn_step_counter": self.learn_step_counter,
            },
            target_path,
        )

    def load(self, path: Union[str, Path]) -> None:
        """Charge les poids et l'état de l'agent depuis un fichier."""
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.learn_step_counter = int(checkpoint.get("learn_step_counter", 0))
        self.target_net.eval()