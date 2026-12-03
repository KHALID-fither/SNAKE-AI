"""Interface RL commune aux quatre agents (contrat du cahier des charges).

    state = env.reset()
    next_state, reward, done, info = env.step(action)

Modélisation MDP (conforme à la section 4.2 du Cahier des Charges) :
- Grille           : 20 x 20 cases par défaut.
- Actions (3)      : 0 tout droit, 1 tourner à gauche, 2 tourner à droite.
- État (11 booléens, 2^11 = 2048 états) :
        [0:3]  danger immédiat (devant, gauche, droite)
        [3:7]  direction courante en one-hot (gauche, droite, haut, bas)
        [7:11] position relative de la pomme (haut, bas, gauche, droite)
- Récompenses      : +10.0 pomme, -10.0 collision, -0.01 pas neutre.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from game import (
    CLOCKWISE_DIRECTIONS,
    DEFAULT_GRID_HEIGHT,
    DEFAULT_GRID_WIDTH,
    Direction,
    SnakeGame,
)

TOUT_DROIT = 0
TOURNER_GAUCHE = 1
TOURNER_DROITE = 2

NB_ACTIONS = 3
TAILLE_ETAT = 11

RECOMPENSE_POMME = 10.0
RECOMPENSE_COLLISION = -10.0
RECOMPENSE_PAS = -0.01


class SnakeEnv:
    """Enveloppe `SnakeGame` en mode headless pour l'entraînement RL."""

    def __init__(
        self,
        grid_width: int = DEFAULT_GRID_WIDTH,
        grid_height: int = DEFAULT_GRID_HEIGHT,
        pas_max_sans_pomme: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        self.game = SnakeGame(
            grid_width=grid_width,
            grid_height=grid_height,
            headless=True,
            seed=seed,
        )
        self.pas_max_sans_pomme = pas_max_sans_pomme
        self.pas_sans_pomme = 0
        self.pas_total = 0

    def reset(self) -> np.ndarray:
        self.game.reset()
        self.pas_sans_pomme = 0
        self.pas_total = 0
        return self.get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        if self.game.game_over:
            raise RuntimeError(
                "Épisode déjà terminé : appeler env.reset() avant un nouvel appel à step()."
            )

        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(
                f"action invalide : attendu entier 0, 1 ou 2, reçu {action!r}"
            )
        action_int = int(action)
        if action_int not in (TOUT_DROIT, TOURNER_GAUCHE, TOURNER_DROITE):
            raise ValueError(
                f"action invalide : attendu 0, 1 ou 2, reçu {action_int}"
            )

        score_avant = self.game.score
        game_over, _, ate_apple = self.game.play_step(
            action=action_int, auto_render=False
        )
        self.pas_total += 1

        if ate_apple or self.game.score > score_avant:
            self.pas_sans_pomme = 0
            if game_over:
                return self.get_state(), RECOMPENSE_POMME, True, self._info("victoire")
            return self.get_state(), RECOMPENSE_POMME, False, self._info("pomme")

        if game_over:
            return self.get_state(), RECOMPENSE_COLLISION, True, self._info("collision")

        self.pas_sans_pomme += 1
        if self.pas_sans_pomme > self.pas_max_sans_pomme * len(self.game.snake):
            self.game.game_over = True
            return self.get_state(), RECOMPENSE_COLLISION, True, self._info("boucle")

        return self.get_state(), RECOMPENSE_PAS, False, self._info("pas")

    def direction_apres(self, action: int) -> Direction:
        return self.game.get_direction_from_action(action)

    def get_state(self) -> np.ndarray:
        tete_x, tete_y = self.game.head
        dx, dy = self.game.direction.value
        index = CLOCKWISE_DIRECTIONS.index(self.game.direction)

        devant = CLOCKWISE_DIRECTIONS[index].value
        droite = CLOCKWISE_DIRECTIONS[(index + 1) % 4].value
        gauche = CLOCKWISE_DIRECTIONS[(index - 1) % 4].value

        if self.game.apple is None:
            pomme_x, pomme_y = tete_x, tete_y
        else:
            pomme_x, pomme_y = self.game.apple

        valeurs = [
            # [0:3] Danger immédiat : devant, gauche, droite
            self._danger((tete_x + devant[0], tete_y + devant[1])),
            self._danger((tete_x + gauche[0], tete_y + gauche[1])),
            self._danger((tete_x + droite[0], tete_y + droite[1])),
            # [3:7] Direction courante (one-hot) : gauche, droite, haut, bas
            dx == -1,
            dx == 1,
            dy == -1,
            dy == 1,
            # [7:11] Position relative de la pomme : haut, bas, gauche, droite
            pomme_y < tete_y,
            pomme_y > tete_y,
            pomme_x < tete_x,
            pomme_x > tete_x,
        ]
        return np.array(valeurs, dtype=np.float32)

    def _danger(self, point: Tuple[int, int]) -> bool:
        return self.game.is_collision(point)

    def _info(self, evenement: str) -> Dict[str, Any]:
        return {
            "score": self.game.score,
            "pas_total": self.pas_total,
            "longueur": len(self.game.snake),
            "evenement": evenement,
        }

    @property
    def score(self) -> int:
        return self.game.score

    def close(self) -> None:
        self.game.close()
