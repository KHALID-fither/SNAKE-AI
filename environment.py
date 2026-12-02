"""Interface RL commune aux quatre agents (contrat du cahier des charges).

    state = env.reset()
    next_state, reward, done, info = env.step(action)

Modelisation MDP (conforme a la section 4.2 du Cahier des Charges) :
- Grille           : 20 x 20 cases par defaut.
- Actions (3)      : 0 tout droit, 1 tourner a gauche, 2 tourner a droite.
- Etat (11 booleens, 2^11 = 2048 etats) :
        [0:3]  danger immediat (devant, gauche, droite)
        [3:7]  direction courante en one-hot (gauche, droite, haut, bas)
        [7:11] position relative de la pomme (haut, bas, gauche, droite)
- Recompenses      : +10.0 pomme, -10.0 collision, -0.01 pas neutre.
"""

import numpy as np

from game import COLONNES, LIGNES, JeuSnake

TOUT_DROIT = 0
TOURNER_GAUCHE = 1
TOURNER_DROITE = 2

NB_ACTIONS = 3
TAILLE_ETAT = 11

RECOMPENSE_POMME = 10.0
RECOMPENSE_COLLISION = -10.0
RECOMPENSE_PAS = -0.01

# Directions dans le sens horaire a l'ecran (y croit vers le bas) :
# droite, bas, gauche, haut.
SENS_HORAIRE = [(1, 0), (0, 1), (-1, 0), (0, -1)]


class SnakeEnv:
    """Enveloppe le moteur de jeu pour qu'un agent puisse apprendre sans affichage."""

    def __init__(self, colonnes=COLONNES, lignes=LIGNES, pas_max_sans_pomme=100):
        self.jeu = JeuSnake(colonnes, lignes)
        self.pas_max_sans_pomme = pas_max_sans_pomme
        self.pas_sans_pomme = 0
        self.pas_total = 0

    def reset(self):
        self.jeu.reset()
        self.pas_sans_pomme = 0
        self.pas_total = 0
        return self.get_state()

    def step(self, action):
        if self.jeu.termine:
            raise RuntimeError(
                "Episode deja termine : appeler env.reset() avant un nouvel appel a step()."
            )

        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(
                f"action invalide : attendu entier 0, 1 ou 2, recu {action!r}"
            )
        action = int(action)
        if action not in (TOUT_DROIT, TOURNER_GAUCHE, TOURNER_DROITE):
            raise ValueError(
                f"action invalide : attendu 0, 1 ou 2, recu {action}"
            )

        self.jeu.changer_direction(self.direction_apres(action))

        score_avant = self.jeu.score
        self.jeu.avancer()
        self.pas_total += 1

        # Verifier la pomme avant self.jeu.termine pour distinguer une victoire
        # (grille pleine) d'une collision.
        if self.jeu.score > score_avant:
            self.pas_sans_pomme = 0
            if self.jeu.termine:
                return self.get_state(), RECOMPENSE_POMME, True, self.info("victoire")
            return self.get_state(), RECOMPENSE_POMME, False, self.info("pomme")

        if self.jeu.termine:
            return self.get_state(), RECOMPENSE_COLLISION, True, self.info("collision")

        self.pas_sans_pomme += 1
        if self.pas_sans_pomme > self.pas_max_sans_pomme * len(self.jeu.serpent):
            self.jeu.termine = True
            return self.get_state(), RECOMPENSE_COLLISION, True, self.info("boucle")

        return self.get_state(), RECOMPENSE_PAS, False, self.info("pas")

    def direction_apres(self, action):
        index = SENS_HORAIRE.index(self.jeu.direction)
        if action == TOURNER_DROITE:
            index = (index + 1) % 4
        elif action == TOURNER_GAUCHE:
            index = (index - 1) % 4
        return SENS_HORAIRE[index]

    def get_state(self):
        tete_x, tete_y = self.jeu.serpent[0]
        dx, dy = self.jeu.direction
        index = SENS_HORAIRE.index(self.jeu.direction)

        devant = SENS_HORAIRE[index]
        droite = SENS_HORAIRE[(index + 1) % 4]
        gauche = SENS_HORAIRE[(index - 1) % 4]

        if self.jeu.pomme is None:
            pomme_x, pomme_y = tete_x, tete_y
        else:
            pomme_x, pomme_y = self.jeu.pomme

        valeurs = [
            # [0:3] Danger immediat : devant, gauche, droite
            self.danger(tete_x + devant[0], tete_y + devant[1]),
            self.danger(tete_x + gauche[0], tete_y + gauche[1]),
            self.danger(tete_x + droite[0], tete_y + droite[1]),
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

    def danger(self, x, y):
        if x < 0 or x >= self.jeu.colonnes or y < 0 or y >= self.jeu.lignes:
            return True
        return (x, y) in self.jeu.serpent[:-1]

    def info(self, evenement):
        return {
            "score": self.jeu.score,
            "pas_total": self.pas_total,
            "longueur": len(self.jeu.serpent),
            "evenement": evenement,
        }

    @property
    def score(self):
        return self.jeu.score
