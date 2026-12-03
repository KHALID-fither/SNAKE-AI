"""Module des algorithmes tabulaires (Q-Learning & SARSA) pour SNAKE-AI.

Ce module implémente pour l'instant la structure de données ``QTable``
correspondant à la tâche Jira SNAKE-17 (T12 — Sprint 1).
Les mécanismes d'apprentissage (équation de Bellman — T13, politique
epsilon-greedy — T14, et variante SARSA) viendront s'appuyer directement
sur cette interface sans la casser.

Contrat d'interface avec ``SnakeEnv`` (``environment.py``) :
- ``state`` : séquence de 11 booléens (ou entiers binaires 0/1)
  ``[D_Devant, D_Gauche, D_Droite, Dir_L, Dir_R, Dir_U, Dir_D,
   P_Devant, P_Derriere, P_Gauche, P_Droite]``
- ``action`` : entier dans ``{0, 1, 2}`` (0: tout droit, 1: droite, 2: gauche)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np

# Constantes alignées sur l'architecture commune SNAKE-AI
STATE_SIZE: int = 11
NUM_STATES: int = 1 << STATE_SIZE  # 2^11 = 2048 états encodables
NUM_ACTIONS: int = 3  # {0: tout droit, 1: tourner à droite, 2: tourner à gauche}

StateLike = Union[Sequence[Union[bool, int]], np.ndarray]


class QTable:
    """Table Q tabulaire adossée à un tableau NumPy de dimensions (2048, 3).

    Chaque état booléen de 11 éléments est encodé bijectivement en un entier
    dans ``[0, 2047]`` afin d'offrir un accès en temps constant O(1), une
    empreinte mémoire fixe (~50 Ko) et une sérialisation exacte via NumPy.

    Un masque booléen interne suit les états effectivement mis à jour (ou
    explicitement marqués comme visités) pour mesurer l'exploration sans
    introduire d'effet de bord lors des simples lectures.
    """

    def __init__(
        self,
        num_states: int = NUM_STATES,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        """Initialise la table Q à zéro et le suivi des états visités.

        Args:
            num_states: Nombre total d'états indexables (2048 par défaut).
            num_actions: Nombre d'actions possibles par état (3 par défaut).

        Raises:
            ValueError: Si ``num_states`` ou ``num_actions`` n'est pas
                strictement positif.
        """
        if num_states <= 0 or num_actions <= 0:
            raise ValueError(
                "num_states et num_actions doivent être strictement positifs."
            )

        self._num_states: int = num_states
        self._num_actions: int = num_actions
        self._table: np.ndarray = np.zeros(
            (num_states, num_actions), dtype=np.float64
        )
        self._visited: np.ndarray = np.zeros(num_states, dtype=bool)

    @property
    def num_states(self) -> int:
        """Retourne la capacité maximale en nombre d'états de la table."""
        return self._num_states

    @property
    def num_actions(self) -> int:
        """Retourne le nombre d'actions par état."""
        return self._num_actions

    @property
    def shape(self) -> tuple[int, int]:
        """Retourne les dimensions ``(num_states, num_actions)`` de la table."""
        return (self._num_states, self._num_actions)

    @property
    def visited_states_count(self) -> int:
        """Retourne le nombre d'états distincts visités jusqu'à présent."""
        return int(np.count_nonzero(self._visited))

    @staticmethod
    def encode_state(state: StateLike) -> int:
        """Convertit un vecteur de 11 booléens en indice entier dans [0, 2047].

        Encodage binaire (little-endian par position) :
        ``index = sum(bit_i * 2^i pour i dans 0..10)``.

        Args:
            state: Séquence ou tableau NumPy 1D de 11 booléens (ou 0/1).

        Returns:
            Un entier unique compris entre 0 et 2047 inclus.

        Raises:
            ValueError: Si la taille n'est pas égale à 11 ou si un élément
                n'est pas un booléen / entier binaire (0 ou 1).
        """
        if isinstance(state, np.ndarray):
            if state.ndim != 1 or state.shape[0] != STATE_SIZE:
                raise ValueError(
                    f"L'état doit être un vecteur 1D de taille {STATE_SIZE}, "
                    f"reçu shape={state.shape}."
                )
            elements = state.tolist()
        else:
            if len(state) != STATE_SIZE:
                raise ValueError(
                    f"L'état doit contenir exactement {STATE_SIZE} éléments, "
                    f"reçu {len(state)}."
                )
            elements = state

        index = 0
        for bit_pos, value in enumerate(elements):
            if isinstance(value, (bool, np.bool_)):
                bit = 1 if value else 0
            elif isinstance(value, (int, np.integer)) and value in (0, 1):
                bit = int(value)
            else:
                raise ValueError(
                    f"Élément invalide à l'indice {bit_pos}: {value!r}. "
                    "Chaque composante de l'état doit être un booléen ou 0/1."
                )
            index |= bit << bit_pos

        return index

    @staticmethod
    def decode_state(index: int) -> tuple[bool, ...]:
        """Opération inverse de ``encode_state`` (utile pour le débogage et les tests).

        Args:
            index: Indice entier compris entre 0 et 2047 inclus.

        Returns:
            Tuple de 11 booléens correspondant à l'indice fourni.

        Raises:
            ValueError: Si ``index`` est hors de ``[0, 2047]``.
        """
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
            raise ValueError(f"L'indice doit être un entier, reçu {index!r}.")
        if not (0 <= index < NUM_STATES):
            raise ValueError(
                f"Indice hors bornes : {index}. Attendu dans [0, {NUM_STATES - 1}]."
            )

        return tuple(bool((index >> bit_pos) & 1) for bit_pos in range(STATE_SIZE))

    def _validate_action(self, action: int) -> int:
        """Valide qu'une action appartient bien à {0, 1, 2}."""
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError(f"L'action doit être un entier, reçu {action!r}.")
        action_int = int(action)
        if not (0 <= action_int < self._num_actions):
            raise ValueError(
                f"Action invalide : {action_int}. "
                f"Attendu dans [0, {self._num_actions - 1}]."
            )
        return action_int

    def is_visited(self, state: StateLike) -> bool:
        """Indique si l'état donné a déjà été visité ou mis à jour."""
        idx = self.encode_state(state)
        return bool(self._visited[idx])

    def mark_visited(self, state: StateLike) -> None:
        """Marque explicitement un état comme visité pour le suivi d'exploration."""
        idx = self.encode_state(state)
        self._visited[idx] = True

    def get_q_values(self, state: StateLike) -> np.ndarray:
        """Retourne une copie du vecteur des 3 valeurs Q associées à ``state``.

        Une copie est renvoyée afin d'empêcher toute modification involontaire
        en place de la table interne.

        Args:
            state: Vecteur d'état de 11 booléens.

        Returns:
            Tableau NumPy 1D de forme ``(3,)`` et de type ``float64``.
        """
        idx = self.encode_state(state)
        return self._table[idx].copy()

    def get_q(self, state: StateLike, action: int) -> float:
        """Retourne la valeur scalaire Q(state, action).

        Args:
            state: Vecteur d'état de 11 booléens.
            action: Entier dans ``{0, 1, 2}``.

        Returns:
            Valeur Q courante sous forme de ``float`` Python.
        """
        idx = self.encode_state(state)
        act = self._validate_action(action)
        return float(self._table[idx, act])

    def set_q(self, state: StateLike, action: int, value: float) -> None:
        """Met à jour la valeur Q(state, action) et marque l'état comme visité.

        Args:
            state: Vecteur d'état de 11 booléens.
            action: Entier dans ``{0, 1, 2}``.
            value: Nouvelle valeur numérique finie (non NaN, non infinie).

        Raises:
            ValueError: Si ``value`` n'est pas un nombre fini.
        """
        idx = self.encode_state(state)
        act = self._validate_action(action)

        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.number)
        ):
            raise ValueError(
                f"La valeur Q doit être numérique, reçu {value!r}."
            )
        val_float = float(value)
        if not np.isfinite(val_float):
            raise ValueError(
                f"La valeur Q doit être finie (non NaN/Inf), reçu {value!r}."
            )

        self._table[idx, act] = val_float
        self._visited[idx] = True

    def reset(self) -> None:
        """Réinitialise toutes les valeurs Q à 0.0 et efface le suivi des visites."""
        self._table.fill(0.0)
        self._visited.fill(False)

    def save(self, filepath: Union[str, Path]) -> Path:
        """Sauvegarde la table Q et le masque de visites au format ``.npz``.

        Args:
            filepath: Chemin du fichier cible (l'extension ``.npz`` est ajoutée
                automatiquement si elle est absente).

        Returns:
            Chemin effectif du fichier sauvegardé.
        """
        path = Path(filepath)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            q_values=self._table,
            visited=self._visited,
        )
        return path

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> QTable:
        """Recharge une table Q précédemment sauvegardée au format ``.npz``.

        Args:
            filepath: Chemin vers le fichier ``.npz``.

        Returns:
            Nouvelle instance ``QTable`` contenant les valeurs et le suivi
            des visites exactement restaurés.

        Raises:
            FileNotFoundError: Si le fichier n'existe pas.
            ValueError: Si le contenu du fichier est corrompu ou incompatible.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Fichier de table Q introuvable : {path}")

        with np.load(path, allow_pickle=False) as data:
            if "q_values" not in data or "visited" not in data:
                raise ValueError(
                    "Fichier invalide : clés 'q_values' et 'visited' requises."
                )
            q_values = data["q_values"]
            visited = data["visited"]

        if q_values.ndim != 2:
            raise ValueError(
                f"Dimensions invalides pour 'q_values' : {q_values.shape}."
            )
        num_states, num_actions = q_values.shape
        if visited.shape != (num_states,):
            raise ValueError(
                f"Dimensions incompatibles pour 'visited' : {visited.shape}, "
                f"attendu ({num_states},)."
            )

        instance = cls(num_states=num_states, num_actions=num_actions)
        instance._table = np.array(q_values, dtype=np.float64, copy=True)
        instance._visited = np.array(visited, dtype=bool, copy=True)
        return instance