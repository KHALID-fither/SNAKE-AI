import random

from game import BAS, DROITE, GAUCHE, HAUT, JeuSnake


def test_etat_initial():
    jeu = JeuSnake()
    assert jeu.serpent[0] == (10, 10)
    assert len(jeu.serpent) == 3
    assert jeu.direction == DROITE
    assert jeu.score == 0
    assert not jeu.termine


def test_la_pomme_n_apparait_pas_sur_le_serpent():
    random.seed(1)
    for _ in range(50):
        jeu = JeuSnake()
        assert jeu.pomme not in jeu.serpent


def test_avancer_deplace_le_serpent():
    jeu = JeuSnake()
    jeu.pomme = (0, 0)
    jeu.avancer()
    assert jeu.serpent[0] == (11, 10)
    assert len(jeu.serpent) == 3


def test_demi_tour_interdit():
    jeu = JeuSnake()
    jeu.changer_direction(GAUCHE)
    assert jeu.direction == DROITE


def test_virage_autorise():
    jeu = JeuSnake()
    jeu.changer_direction(HAUT)
    assert jeu.direction == HAUT
    jeu.changer_direction(GAUCHE)
    assert jeu.direction == GAUCHE


def test_manger_allonge_le_serpent():
    jeu = JeuSnake()
    jeu.pomme = (11, 10)
    jeu.avancer()
    assert jeu.score == 1
    assert len(jeu.serpent) == 4


def test_collision_avec_le_mur():
    jeu = JeuSnake()
    jeu.pomme = (0, 0)
    for _ in range(20):
        jeu.avancer()
    assert jeu.termine


def test_collision_avec_le_corps():
    jeu = JeuSnake()
    jeu.serpent = [(5, 5), (5, 6), (4, 6), (4, 5)]
    jeu.pomme = (0, 0)
    jeu.direction = GAUCHE
    jeu.changer_direction(BAS)
    jeu.avancer()
    assert jeu.termine


def test_avancer_ne_fait_rien_apres_la_fin():
    jeu = JeuSnake()
    jeu.termine = True
    avant = list(jeu.serpent)
    jeu.avancer()
    assert jeu.serpent == avant


def test_reset_remet_a_zero():
    jeu = JeuSnake()
    jeu.pomme = (11, 10)
    jeu.avancer()
    jeu.reset()
    assert jeu.score == 0
    assert len(jeu.serpent) == 3
    assert not jeu.termine


def test_grille_personnalisee():
    jeu = JeuSnake(colonnes=10, lignes=10)
    assert jeu.colonnes == 10
    assert jeu.serpent[0] == (5, 5)
