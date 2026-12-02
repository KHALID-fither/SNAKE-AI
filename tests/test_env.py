import random

import numpy as np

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


def test_reset_renvoie_un_etat_valide():
    env = SnakeEnv()
    state = env.reset()
    assert state.shape == (TAILLE_ETAT,)
    assert state.dtype == np.float32
    assert set(np.unique(state)).issubset({0.0, 1.0})


def test_step_renvoie_quatre_valeurs():
    env = SnakeEnv()
    env.reset()
    resultat = env.step(TOUT_DROIT)
    assert len(resultat) == 4
    next_state, reward, done, info = resultat
    assert next_state.shape == (TAILLE_ETAT,)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    assert "score" in info


def test_une_seule_direction_active():
    env = SnakeEnv()
    state = env.reset()
    assert state[3:7].sum() == 1.0


def test_tourner_a_droite():
    env = SnakeEnv()
    env.reset()
    assert env.jeu.direction == (1, 0)
    env.step(TOURNER_DROITE)
    assert env.jeu.direction == (0, 1)


def test_tourner_a_gauche():
    env = SnakeEnv()
    env.reset()
    env.step(TOURNER_GAUCHE)
    assert env.jeu.direction == (0, -1)


def test_tout_droit_garde_la_direction():
    env = SnakeEnv()
    env.reset()
    env.step(TOUT_DROIT)
    assert env.jeu.direction == (1, 0)


def test_recompense_pomme():
    env = SnakeEnv()
    env.reset()
    tete_x, tete_y = env.jeu.serpent[0]
    env.jeu.pomme = (tete_x + 1, tete_y)
    _, reward, done, info = env.step(TOUT_DROIT)
    assert reward == RECOMPENSE_POMME
    assert not done
    assert info["score"] == 1


def test_recompense_pas_neutre():
    env = SnakeEnv()
    env.reset()
    env.jeu.pomme = (0, 0)
    _, reward, done, _ = env.step(TOUT_DROIT)
    assert reward == RECOMPENSE_PAS
    assert not done


def test_recompense_collision():
    env = SnakeEnv()
    env.reset()
    env.jeu.pomme = (0, 0)
    reward, done = 0.0, False
    for _ in range(30):
        _, reward, done, _ = env.step(TOUT_DROIT)
        if done:
            break
    assert done
    assert reward == RECOMPENSE_COLLISION


def test_danger_signale_avant_la_mort():
    env = SnakeEnv()
    env.reset()
    env.jeu.pomme = (0, 0)
    for _ in range(30):
        if env.get_state()[0] == 1.0:
            return
        _, _, done, _ = env.step(TOUT_DROIT)
        assert not done, "le danger aurait du etre signale avant la collision"
    raise AssertionError("danger jamais signale")


def test_partie_en_boucle_se_termine():
    env = SnakeEnv(pas_max_sans_pomme=5)
    env.reset()
    env.jeu.pomme = (0, 0)
    done = False
    for _ in range(300):
        _, _, done, _ = env.step(TOURNER_DROITE)
        if done:
            break
    assert done


def test_action_invalide_leve_une_erreur():
    env = SnakeEnv()
    env.reset()
    try:
        env.step(7)
    except ValueError:
        return
    raise AssertionError("une action invalide doit lever ValueError")


def test_reset_remet_les_compteurs_a_zero():
    env = SnakeEnv()
    env.reset()
    for _ in range(5):
        env.step(TOUT_DROIT)
    env.reset()
    assert env.score == 0
    assert env.pas_total == 0


def test_cent_parties_aleatoires():
    random.seed(0)
    env = SnakeEnv()
    for _ in range(100):
        env.reset()
        for _ in range(500):
            _, _, done, _ = env.step(random.randrange(NB_ACTIONS))
            if done:
                break
