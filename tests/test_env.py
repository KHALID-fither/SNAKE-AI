import random

import numpy as np
import pytest

from environment import (
    NB_ACTIONS,
    RECOMPENSE_COLLISION,
    RECOMPENSE_PAS,
    RECOMPENSE_POMME,
    TAILLE_ETAT,
    TOURNER_DROITE,
    TOURNER_GAUCHE,
    TOUT_DROIT,
    SnakeEnv,
)
from game import Direction


@pytest.fixture
def env():
    """Fournit un environnement SnakeEnv réinitialisé avec une graine fixe."""
    instance = SnakeEnv(seed=0)
    instance.reset()
    return instance


# ---------------------------------------------------------------------------
# 1. Contrat de l'environnement et réinitialisation
# ---------------------------------------------------------------------------


def test_reset_renvoie_un_etat_valide(env):
    state = env.reset()
    assert isinstance(state, np.ndarray)
    assert state.shape == (TAILLE_ETAT,)
    assert state.dtype == np.float32
    assert set(np.unique(state)).issubset({0.0, 1.0})
    assert env.score == 0
    assert env.pas_total == 0
    assert not env.game.game_over


def test_step_renvoie_quatre_valeurs(env):
    resultat = env.step(TOUT_DROIT)
    assert len(resultat) == 4
    next_state, reward, done, info = resultat
    assert isinstance(next_state, np.ndarray)
    assert next_state.shape == (TAILLE_ETAT,)
    assert next_state.dtype == np.float32
    assert set(np.unique(next_state)).issubset({0.0, 1.0})
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    assert "score" in info
    assert info["score"] == env.score


def test_step_apres_fin_episode_leve_runtime_error(env):
    env.game.game_over = True
    with pytest.raises(RuntimeError):
        env.step(TOUT_DROIT)


def test_reset_remet_les_compteurs_et_etat_a_zero(env):
    env.game.apple = (0, 0)
    for _ in range(5):
        _, _, done, _ = env.step(TOUT_DROIT)
        if done:
            break

    state = env.reset()
    assert env.score == 0
    assert env.pas_total == 0
    assert state.shape == (TAILLE_ETAT,)
    assert state.dtype == np.float32


@pytest.mark.parametrize("action_invalide", [-1, NB_ACTIONS, NB_ACTIONS + 3, True, "0"])
def test_action_invalide_leve_value_error(env, action_invalide):
    with pytest.raises(ValueError):
        env.step(action_invalide)


# ---------------------------------------------------------------------------
# 2. Contrôle des actions et rotations
# ---------------------------------------------------------------------------


def test_tout_droit_garde_la_direction(env):
    direction_initiale = env.game.direction
    env.step(TOUT_DROIT)
    assert env.game.direction == direction_initiale


@pytest.mark.parametrize(
    "direction_depart, direction_attendue",
    [
        (Direction.RIGHT, Direction.DOWN),
        (Direction.DOWN, Direction.LEFT),
        (Direction.LEFT, Direction.UP),
        (Direction.UP, Direction.RIGHT),
    ],
)
def test_tourner_a_droite_cycle_complet(env, direction_depart, direction_attendue):
    env.game.direction = direction_depart
    env.step(TOURNER_DROITE)
    assert env.game.direction == direction_attendue


@pytest.mark.parametrize(
    "direction_depart, direction_attendue",
    [
        (Direction.RIGHT, Direction.UP),
        (Direction.UP, Direction.LEFT),
        (Direction.LEFT, Direction.DOWN),
        (Direction.DOWN, Direction.RIGHT),
    ],
)
def test_tourner_a_gauche_cycle_complet(env, direction_depart, direction_attendue):
    env.game.direction = direction_depart
    env.step(TOURNER_GAUCHE)
    assert env.game.direction == direction_attendue


# ---------------------------------------------------------------------------
# 3. Vecteur d'état (dangers, direction, position de la pomme)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "direction",
    [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP],
)
def test_une_seule_direction_active_sur_toutes_orientations(env, direction):
    env.game.direction = direction
    state = env.get_state()
    assert state[3:7].sum() == 1.0


def test_danger_signale_avant_collision_mur(env):
    env.game.apple = (0, 0)
    max_pas = env.game.grid_width + env.game.grid_height
    for _ in range(max_pas):
        state = env.get_state()
        if state[0] == 1.0:
            _, reward, done, _ = env.step(TOUT_DROIT)
            assert done
            assert reward == RECOMPENSE_COLLISION
            return
        _, _, done, _ = env.step(TOUT_DROIT)
        assert not done, "La collision ne doit pas survenir avant le signalement du danger"
    pytest.fail("Le danger face au mur n'a pas été signalé avant la collision")


def test_danger_signale_avant_collision_corps(env):
    # Serpent enroulé : tête en (5, 5) orientée vers LEFT, corps en (6, 5), (6, 6), (5, 6), (4, 6)
    env.game.snake = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)]
    env.game.direction = Direction.LEFT
    env.game.apple = (0, 0)

    etat_avant_virage = env.get_state()
    assert etat_avant_virage[1] == 1.0  # Danger à gauche (en bas en (5, 6))

    env.game.direction = Direction.DOWN
    etat_face_au_corps = env.get_state()
    assert not np.array_equal(etat_avant_virage, etat_face_au_corps)
    assert etat_face_au_corps[0] == 1.0


def test_capteur_danger_cohérent_avec_liberation_queue(env):
    # 4 segments : la queue en (5, 6) va se libérer si aucune pomme n'est dessus
    env.game.snake = [(5, 5), (6, 5), (6, 6), (5, 6)]
    env.game.direction = Direction.LEFT
    env.game.apple = (0, 0)

    state = env.get_state()
    assert state[1] == 0.0  # Tourner à gauche vers (5, 6) est sans danger

    _, reward, done, _ = env.step(TOURNER_GAUCHE)
    assert not done
    assert reward == RECOMPENSE_PAS


def test_etat_change_quand_la_position_de_la_pomme_change(env):
    tete_x, tete_y = env.game.head
    env.game.direction = Direction.RIGHT
    env.game.apple = (min(tete_x + 2, env.game.grid_width - 1), tete_y)
    etat_pomme_devant = env.get_state()

    env.game.apple = (max(tete_x - 2, 0), tete_y)
    etat_pomme_derriere = env.get_state()

    env.game.apple = (tete_x, max(tete_y - 2, 0))
    etat_pomme_au_dessus = env.get_state()

    env.game.apple = (tete_x, min(tete_y + 2, env.game.grid_height - 1))
    etat_pomme_en_dessous = env.get_state()

    etats = [
        etat_pomme_devant,
        etat_pomme_derriere,
        etat_pomme_au_dessus,
        etat_pomme_en_dessous,
    ]
    assert all(
        not np.array_equal(etats[i], etats[j])
        for i in range(len(etats))
        for j in range(i + 1, len(etats))
    )


# ---------------------------------------------------------------------------
# 4. Récompenses et fins de partie
# ---------------------------------------------------------------------------


def test_recompense_pomme(env):
    tete_x, tete_y = env.game.head
    env.game.direction = Direction.RIGHT
    env.game.apple = (tete_x + 1, tete_y)

    next_state, reward, done, info = env.step(TOUT_DROIT)
    assert next_state.shape == (TAILLE_ETAT,)
    assert reward == RECOMPENSE_POMME
    assert not done
    assert info["score"] == 1
    assert info["evenement"] == "pomme"


def test_recompense_pas_neutre(env):
    env.game.apple = (0, 0)
    _, reward, done, info = env.step(TOUT_DROIT)
    assert reward == RECOMPENSE_PAS
    assert not done
    assert info["score"] == 0
    assert info["evenement"] == "pas"


def test_recompense_collision(env):
    env.game.apple = (0, 0)
    env.game.direction = Direction.RIGHT
    tete_x, _ = env.game.head
    distance_mur = env.game.grid_width - tete_x

    reward = RECOMPENSE_PAS
    done = False
    info = {}
    for _ in range(distance_mur + 1):
        _, reward, done, info = env.step(TOUT_DROIT)
        if done:
            break

    assert done
    assert reward == RECOMPENSE_COLLISION
    assert info["evenement"] == "collision"


def test_partie_en_boucle_se_termine_sur_limite_sans_pomme():
    limite = 5
    env = SnakeEnv(pas_max_sans_pomme=limite, seed=0)
    env.reset()
    env.game.apple = (0, 0)

    seuil_max = limite * len(env.game.snake) + 1
    done = False
    info = {}
    for _ in range(seuil_max + 2):
        _, _, done, info = env.step(TOURNER_DROITE)
        if done:
            break

    assert done
    assert info["evenement"] == "boucle"
    assert env.pas_total == seuil_max


# ---------------------------------------------------------------------------
# 5. Stabilité RL sur plusieurs épisodes
# ---------------------------------------------------------------------------


def test_cent_parties_aleatoires(env):
    rng = random.Random(123)
    for _ in range(100):
        state = env.reset()
        assert state.shape == (TAILLE_ETAT,)
        assert state.dtype == np.float32

        for _ in range(500):
            action = rng.randrange(NB_ACTIONS)
            next_state, reward, done, info = env.step(action)

            assert next_state.shape == (TAILLE_ETAT,)
            assert next_state.dtype == np.float32
            assert set(np.unique(next_state)).issubset({0.0, 1.0})
            assert isinstance(reward, float)
            assert isinstance(done, bool)
            assert isinstance(info, dict)
            assert info.get("score") == env.score
            assert env.score >= 0
            assert env.pas_total >= 1

            if done:
                break
