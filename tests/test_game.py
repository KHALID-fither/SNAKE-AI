import random

import pytest

from game import Direction, SnakeGame


@pytest.fixture
def rng_isole():
    """Isole l'état global du générateur aléatoire pour garantir la reproductibilité."""
    etat_initial = random.getstate()
    random.seed(1)
    yield
    random.setstate(etat_initial)


# ---------------------------------------------------------------------------
# 1. Initialisation et configuration de grille
# ---------------------------------------------------------------------------


def test_etat_initial():
    jeu = SnakeGame(headless=True, seed=1)
    assert jeu.head == (10, 10)
    assert len(jeu.snake) == 3
    assert jeu.direction == Direction.RIGHT
    assert jeu.score == 0
    assert not jeu.game_over
    assert jeu.apple not in jeu.snake


def test_grille_personnalisee_asymetrique():
    jeu = SnakeGame(grid_width=12, grid_height=8, headless=True, seed=1)
    assert jeu.grid_width == 12
    assert jeu.grid_height == 8
    assert jeu.head == (6, 4)
    assert jeu.apple is not None
    x_p, y_p = jeu.apple
    assert 0 <= x_p < 12
    assert 0 <= y_p < 8


def test_grille_trop_petite_leve_value_error():
    with pytest.raises(ValueError):
        SnakeGame(grid_width=4, grid_height=4, headless=True)


# ---------------------------------------------------------------------------
# 2. Placement de la pomme
# ---------------------------------------------------------------------------


def test_la_pomme_n_apparait_pas_sur_le_serpent_et_reste_dans_la_grille(rng_isole):
    for i in range(100):
        jeu = SnakeGame(headless=True, seed=i)
        assert jeu.apple is not None
        x_p, y_p = jeu.apple
        assert 0 <= x_p < jeu.grid_width
        assert 0 <= y_p < jeu.grid_height
        assert jeu.apple not in jeu.snake


def test_placement_pomme_grille_pleine():
    # Grille 5x5 (25 cases) : 24 segments occupent toute la grille sauf (0, 1)
    jeu = SnakeGame(grid_width=5, grid_height=5, headless=True, seed=1)
    serpent_24 = [
        (0, 0), (1, 0), (2, 0), (3, 0), (4, 0),
        (4, 1), (3, 1), (2, 1), (1, 1),
        (1, 2), (2, 2), (3, 2), (4, 2),
        (4, 3), (3, 3), (2, 3), (1, 3), (0, 3),
        (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),
        (0, 2),
    ]
    jeu.snake = serpent_24
    jeu.direction = Direction.DOWN
    jeu.apple = (0, 1)

    game_over, score, ate_apple = jeu.play_step(auto_render=False)

    assert ate_apple
    assert len(jeu.snake) == 25
    assert jeu.apple is None
    assert game_over
    assert jeu.game_over
    assert score == 1


# ---------------------------------------------------------------------------
# 3. Déplacement et directions
# ---------------------------------------------------------------------------


def test_play_step_deplace_le_serpent():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.apple = (0, 0)
    jeu.play_step(auto_render=False)
    assert jeu.head == (11, 10)
    assert len(jeu.snake) == 3


@pytest.mark.parametrize(
    "direction_depart, direction_interdite",
    [
        (Direction.RIGHT, Direction.LEFT),
        (Direction.LEFT, Direction.RIGHT),
        (Direction.UP, Direction.DOWN),
        (Direction.DOWN, Direction.UP),
    ],
)
def test_demi_tour_interdit_toutes_directions(direction_depart, direction_interdite):
    jeu = SnakeGame(headless=True, seed=1)
    jeu.direction = direction_depart
    jeu.set_direction(direction_interdite)
    assert jeu.direction == direction_depart


def test_virages_autorises_entre_deux_ticks():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.apple = (0, 0)

    jeu.set_direction(Direction.UP)
    assert jeu.direction == Direction.UP
    jeu.play_step(auto_render=False)
    assert jeu.head == (10, 9)

    jeu.set_direction(Direction.LEFT)
    assert jeu.direction == Direction.LEFT
    jeu.play_step(auto_render=False)
    assert jeu.head == (9, 9)


def test_suivre_sa_propre_queue_est_autorise_et_sans_collision():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.snake = [(5, 5), (6, 5), (6, 6), (5, 6)]
    jeu.apple = (0, 0)
    jeu.direction = Direction.LEFT
    jeu.set_direction(Direction.DOWN)  # La queue en (5, 6) se libère au même tick

    assert not jeu.is_collision()
    assert not jeu.is_collision((5, 6))

    game_over, _, ate_apple = jeu.play_step(auto_render=False)
    assert not ate_apple
    assert not game_over
    assert not jeu.game_over
    assert jeu.head == (5, 6)
    assert len(jeu.snake) == 4


def test_entrer_dans_sa_queue_en_mangeant_est_une_collision():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.snake = [(5, 5), (6, 5), (6, 6), (5, 6)]
    jeu.apple = (5, 6)  # Si la pomme est sur la queue, le serpent grandit et la queue reste
    jeu.direction = Direction.DOWN

    assert jeu.is_collision()
    game_over, _, ate_apple = jeu.play_step(auto_render=False)
    assert game_over
    assert not ate_apple


# ---------------------------------------------------------------------------
# 4. Croissance et score
# ---------------------------------------------------------------------------


def test_manger_allonge_le_serpent_et_deplace_la_pomme():
    jeu = SnakeGame(headless=True, seed=1)
    ancienne_pomme = (11, 10)
    jeu.apple = ancienne_pomme

    game_over, score, ate_apple = jeu.play_step(auto_render=False)

    assert not game_over
    assert ate_apple
    assert score == 1
    assert jeu.score == 1
    assert len(jeu.snake) == 4
    assert jeu.head == ancienne_pomme
    assert jeu.apple != ancienne_pomme
    assert jeu.apple not in jeu.snake
    x_p, y_p = jeu.apple
    assert 0 <= x_p < jeu.grid_width
    assert 0 <= y_p < jeu.grid_height


# ---------------------------------------------------------------------------
# 5. Collisions (4 murs et corps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "serpent, direction",
    [
        ([(11, 4), (10, 4), (9, 4)], Direction.RIGHT),  # Mur droit (grid_width=12)
        ([(0, 4), (1, 4), (2, 4)], Direction.LEFT),    # Mur gauche
        ([(5, 0), (5, 1), (5, 2)], Direction.UP),      # Mur haut
        ([(5, 7), (5, 6), (5, 5)], Direction.DOWN),    # Mur bas (grid_height=8)
    ],
)
def test_collision_exacte_avec_les_quatre_murs(serpent, direction):
    jeu = SnakeGame(grid_width=12, grid_height=8, headless=True, seed=1)
    jeu.snake = list(serpent)
    jeu.direction = direction
    jeu.apple = (6, 4)

    assert not jeu.game_over
    assert jeu.is_collision()
    jeu.play_step(auto_render=False)
    assert jeu.game_over


def test_collision_avec_le_corps_realiste():
    jeu = SnakeGame(headless=True, seed=1)
    # 5 segments : tête (5, 5), cou (6, 5), corps (6, 6) et (5, 6), queue (4, 6)
    jeu.snake = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)]
    jeu.apple = (0, 0)
    jeu.direction = Direction.LEFT
    jeu.set_direction(Direction.DOWN)  # Percute (5, 6) qui reste occupé après le mouvement

    assert jeu.is_collision()
    jeu.play_step(auto_render=False)
    assert jeu.game_over


# ---------------------------------------------------------------------------
# 6. Fin de partie et réinitialisation
# ---------------------------------------------------------------------------


def test_play_step_ne_fait_rien_apres_la_fin():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.game_over = True
    avant_serpent = list(jeu.snake)
    avant_score = jeu.score

    game_over, score, ate_apple = jeu.play_step(auto_render=False)
    assert game_over
    assert not ate_apple
    assert jeu.snake == avant_serpent
    assert score == avant_score


def test_reset_apres_game_over():
    jeu = SnakeGame(headless=True, seed=1)
    jeu.apple = (11, 10)
    jeu.play_step(auto_render=False)
    jeu.set_direction(Direction.UP)
    jeu.game_over = True

    jeu.reset()

    assert not jeu.game_over
    assert jeu.score == 0
    assert jeu.direction == Direction.RIGHT
    assert len(jeu.snake) == 3
    assert jeu.head == (10, 10)
    assert jeu.apple not in jeu.snake


# ---------------------------------------------------------------------------
# 7. Stabilité RL (épisodes aléatoires)
# ---------------------------------------------------------------------------


def test_stabilite_episodes_aleatoires_rl():
    """Vérifie qu'aucun invariant n'est violé sur 50 épisodes d'exploration aléatoire."""
    rng = random.Random(42)
    directions = [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]
    jeu = SnakeGame(grid_width=10, grid_height=10, headless=True, seed=42)

    for _ in range(50):
        jeu.reset()
        etapes = 0
        while not jeu.game_over and etapes < 500:
            jeu.set_direction(rng.choice(directions))
            jeu.play_step(auto_render=False)
            etapes += 1
            if not jeu.game_over:
                tete_x, tete_y = jeu.head
                assert 0 <= tete_x < jeu.grid_width
                assert 0 <= tete_y < jeu.grid_height
                assert len(jeu.snake) == len(set(jeu.snake))
                assert jeu.score == len(jeu.snake) - 3
