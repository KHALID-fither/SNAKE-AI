"""
Module game.py — Moteur du jeu Snake pour le projet SNAKE-AI.

API canonique unique du moteur de jeu :
  - Direction (UP, RIGHT, DOWN, LEFT)
  - SnakeGame : grille configurable, déplacements, collisions, génération de
    pommes et double mode (Headless pour l'entraînement RL / Pygame pour le rendu).
"""

import random
from enum import Enum
from typing import Any, List, Optional, Tuple

DEFAULT_GRID_WIDTH = 20
DEFAULT_GRID_HEIGHT = 20


class Direction(Enum):
    """Directions absolues possibles sur la grille (dx, dy)."""

    UP = (0, -1)
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)


# Ordre horaire utilisé pour convertir les actions relatives RL (0, 1, 2)
CLOCKWISE_DIRECTIONS: List[Direction] = [
    Direction.UP,
    Direction.RIGHT,
    Direction.DOWN,
    Direction.LEFT,
]

# Associations de directions opposées pour interdire le demi-tour instantané
OPPOSITE_DIRECTIONS = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}


def _blend_color(
    color_a: Tuple[int, int, int],
    color_b: Tuple[int, int, int],
    t: float,
) -> Tuple[int, int, int]:
    """Interpole linéairement deux couleurs RGB selon un facteur t dans [0, 1]."""
    return (
        int(color_a[0] + (color_b[0] - color_a[0]) * t),
        int(color_a[1] + (color_b[1] - color_a[1]) * t),
        int(color_a[2] + (color_b[2] - color_a[2]) * t),
    )


class SnakeGame:
    """
    Moteur du jeu Snake avec grille configurable et double mode (Pygame / Headless).

    Attributs principaux :
        grid_width (int)  : Largeur de la grille en nombre de cases (défaut : 20).
        grid_height (int) : Hauteur de la grille en nombre de cases (défaut : 20).
        cell_size (int)   : Taille d'une case en pixels pour l'affichage Pygame.
        fps (int)         : Fréquence d'images par seconde en mode graphique (défaut : 30).
        headless (bool)   : Si True, désactive tout rendu et tout import de Pygame.
    """

    PANEL_HEIGHT = 48

    # Palette de couleurs (RGB / RGBA) pour le mode Pygame
    COLOR_BG = (15, 17, 23)
    COLOR_PANEL = (22, 25, 33)
    COLOR_CELL_EVEN = (24, 28, 37)
    COLOR_CELL_ODD = (20, 23, 31)
    COLOR_HEAD = (110, 235, 150)
    COLOR_BODY = (62, 190, 112)
    COLOR_TAIL = (34, 120, 76)
    COLOR_EYE = (15, 17, 23)
    COLOR_EYE_WHITE = (245, 245, 245)
    COLOR_APPLE = (235, 87, 87)
    COLOR_APPLE_HIGHLIGHT = (255, 160, 150)
    COLOR_STEM = (120, 160, 90)
    COLOR_TEXT = (235, 238, 245)
    COLOR_TEXT_MUTED = (130, 140, 160)
    COLOR_ACCENT = (110, 235, 150)
    COLOR_OVERLAY = (10, 12, 17, 215)

    def __init__(
        self,
        grid_width: int = DEFAULT_GRID_WIDTH,
        grid_height: int = DEFAULT_GRID_HEIGHT,
        cell_size: int = 25,
        fps: int = 30,
        headless: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if grid_width < 5 or grid_height < 5:
            raise ValueError(
                f"Dimensions de grille invalides ({grid_width}x{grid_height}). "
                "La largeur et la hauteur doivent être supérieures ou égales à 5."
            )
        if cell_size <= 0:
            raise ValueError("cell_size doit être un entier strictement positif.")
        if fps <= 0:
            raise ValueError("fps doit être un entier strictement positif.")

        self.grid_width = grid_width
        self.grid_height = grid_height
        self.cell_size = cell_size
        self.fps = fps
        self.headless = headless
        self.rng = random.Random(seed)

        self.board_width = self.grid_width * self.cell_size
        self.board_height = self.grid_height * self.cell_size

        # Éléments Pygame (initialisés uniquement si headless=False)
        self._pygame = None
        self.screen = None
        self.clock = None
        self.font = None
        self.font_title = None
        self.font_small = None

        if not self.headless:
            import pygame

            self._pygame = pygame
            pygame.init()
            window_size = (self.board_width, self.board_height + self.PANEL_HEIGHT)
            self.screen = pygame.display.set_mode(window_size)
            pygame.display.set_caption("SNAKE-AI — Intelligent Learning Game")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 22, bold=True)
            self.font_title = pygame.font.SysFont("arial", 34, bold=True)
            self.font_small = pygame.font.SysFont("arial", 12, bold=True)

        # État de la partie
        self.direction: Direction = Direction.RIGHT
        self.snake: List[Tuple[int, int]] = []
        self.apple: Optional[Tuple[int, int]] = None
        self.score: int = 0
        self.high_score: int = 0
        self.steps: int = 0
        self.game_over: bool = False

        self.reset()

    def reset(self) -> None:
        """Réinitialise la partie avec le serpent centré et une nouvelle pomme."""
        center_x = self.grid_width // 2
        center_y = self.grid_height // 2

        self.direction = Direction.RIGHT
        # Serpent initial de longueur 3 (tête en indice 0)
        self.snake = [
            (center_x, center_y),
            (center_x - 1, center_y),
            (center_x - 2, center_y),
        ]
        self.score = 0
        self.steps = 0
        self.game_over = False
        self.apple = self._spawn_apple()

    @property
    def head(self) -> Tuple[int, int]:
        """Retourne les coordonnées (x, y) de la tête du serpent."""
        return self.snake[0]

    def _spawn_apple(self) -> Optional[Tuple[int, int]]:
        """
        Place une pomme aléatoirement sur une case libre de la grille.
        Retourne None si la grille est entièrement remplie (victoire).
        """
        occupied = set(self.snake)
        free_cells = [
            (x, y)
            for x in range(self.grid_width)
            for y in range(self.grid_height)
            if (x, y) not in occupied
        ]
        if not free_cells:
            return None
        return self.rng.choice(free_cells)

    def get_direction_from_action(self, action: int) -> Direction:
        """
        Convertit une action relative RL en direction absolue :
            0 -> Tout droit
            1 -> Tourner à gauche
            2 -> Tourner à droite
        """
        if isinstance(action, bool) or action not in (0, 1, 2):
            raise ValueError(f"Action invalide : {action}. Attendu : 0, 1 ou 2.")

        idx = CLOCKWISE_DIRECTIONS.index(self.direction)
        if action == 0:
            return CLOCKWISE_DIRECTIONS[idx]
        if action == 1:
            return CLOCKWISE_DIRECTIONS[(idx - 1) % 4]
        return CLOCKWISE_DIRECTIONS[(idx + 1) % 4]

    def set_direction(self, new_direction: Direction) -> None:
        """Met à jour la direction en interdisant le demi-tour instantané."""
        if new_direction != OPPOSITE_DIRECTIONS[self.direction]:
            self.direction = new_direction

    def _is_point_blocked(self, point: Tuple[int, int]) -> bool:
        """
        Retourne True si `point` est hors limites ou occupé après le mouvement,
        en tenant compte du fait que la queue se libère si aucune pomme n'est mangée.
        """
        x, y = point
        if x < 0 or x >= self.grid_width or y < 0 or y >= self.grid_height:
            return True

        will_eat = point == self.apple
        body_to_check = self.snake if will_eat else self.snake[:-1]
        return point in body_to_check

    def is_collision(self, point: Optional[Tuple[int, int]] = None) -> bool:
        """
        Vérifie si un déplacement vers `point` (ou vers la case suivante selon
        `self.direction` si `point` est None) provoque une collision avec les
        bordures de la grille ou avec le corps du serpent.
        """
        if point is None:
            dx, dy = self.direction.value
            target = (self.head[0] + dx, self.head[1] + dy)
        else:
            target = point

        return self._is_point_blocked(target)

    def play_step(
        self,
        action: Optional[int] = None,
        direction: Optional[Direction] = None,
        auto_render: bool = True,
    ) -> Tuple[bool, int, bool]:
        """
        Exécute un pas de simulation du jeu.

        Args:
            action: Action relative RL (0=tout droit, 1=gauche, 2=droite).
            direction: Direction absolue (mode clavier). Ignorée si action est fournie.
            auto_render: Met à jour l'affichage Pygame automatiquement si headless=False.

        Returns:
            Tuple (game_over, score, ate_apple).
        """
        if self.game_over:
            return True, self.score, False

        self.steps += 1

        # 1. Mise à jour de la direction
        if action is not None:
            self.direction = self.get_direction_from_action(action)
        elif direction is not None:
            self.set_direction(direction)

        # 2. Calcul de la nouvelle position de la tête
        dx, dy = self.direction.value
        new_head = (self.head[0] + dx, self.head[1] + dy)

        # 3. Vérification unifiée des collisions avant d'appliquer le mouvement
        if self._is_point_blocked(new_head):
            self.game_over = True
            return True, self.score, False

        will_eat = new_head == self.apple

        # 4. Déplacement du serpent
        self.snake.insert(0, new_head)

        if will_eat:
            self.score += 1
            if self.score > self.high_score:
                self.high_score = self.score
            self.apple = self._spawn_apple()
            if self.apple is None:
                # Grille complète : fin de partie par victoire
                self.game_over = True
        else:
            self.snake.pop()

        # 5. Mise à jour graphique en mode Pygame
        if not self.headless and auto_render:
            self.render()
            self.clock.tick(self.fps)

        return self.game_over, self.score, will_eat

    # ------------------------------------------------------------------
    # Méthodes de rendu graphique (Pygame uniquement)
    # ------------------------------------------------------------------

    def _cell_to_pixel(self, x: int, y: int) -> Tuple[int, int]:
        return x * self.cell_size, y * self.cell_size + self.PANEL_HEIGHT

    def _draw_grid(self) -> None:
        pygame = self._pygame
        for x in range(self.grid_width):
            for y in range(self.grid_height):
                color = self.COLOR_CELL_EVEN if (x + y) % 2 == 0 else self.COLOR_CELL_ODD
                px, py = self._cell_to_pixel(x, y)
                pygame.draw.rect(
                    self.screen, color, pygame.Rect(px, py, self.cell_size, self.cell_size)
                )

    def _draw_apple(self) -> None:
        if self.apple is None:
            return
        pygame = self._pygame
        px, py = self._cell_to_pixel(self.apple[0], self.apple[1])
        cx = px + self.cell_size // 2
        cy = py + self.cell_size // 2
        radius = max(self.cell_size // 2 - 5, 4)

        pygame.draw.line(
            self.screen, self.COLOR_STEM, (cx, cy - radius), (cx + 3, cy - radius - 3), 2
        )
        pygame.draw.circle(self.screen, self.COLOR_APPLE, (cx, cy + 1), radius)
        pygame.draw.circle(
            self.screen, self.COLOR_APPLE_HIGHLIGHT, (cx - 3, cy - 2), max(radius // 4, 2)
        )

    def _draw_eyes(self) -> None:
        pygame = self._pygame
        px, py = self._cell_to_pixel(self.head[0], self.head[1])
        cx = px + self.cell_size // 2
        cy = py + self.cell_size // 2

        dx, dy = self.direction.value
        perp_x, perp_y = -dy, dx
        forward_offset = max(self.cell_size // 6, 3)
        side_offset = max(self.cell_size // 5, 4)

        for sign in (1, -1):
            eye_x = cx + dx * forward_offset + perp_x * side_offset * sign
            eye_y = cy + dy * forward_offset + perp_y * side_offset * sign
            pygame.draw.circle(self.screen, self.COLOR_EYE_WHITE, (eye_x, eye_y), 3)
            pygame.draw.circle(self.screen, self.COLOR_EYE, (eye_x + dx, eye_y + dy), 1)

    def _draw_snake(self) -> None:
        pygame = self._pygame
        length = max(len(self.snake) - 1, 1)

        for idx in range(len(self.snake) - 1, -1, -1):
            sx, sy = self.snake[idx]
            px, py = self._cell_to_pixel(sx, sy)

            if idx == 0:
                color = self.COLOR_HEAD
                margin = 1
                radius = 9
            else:
                color = _blend_color(self.COLOR_BODY, self.COLOR_TAIL, idx / length)
                margin = 2 + int(2 * idx / length)
                radius = 7

            rect = pygame.Rect(
                px + margin,
                py + margin,
                self.cell_size - 2 * margin,
                self.cell_size - 2 * margin,
            )
            pygame.draw.rect(self.screen, color, rect, border_radius=radius)

        self._draw_eyes()

    def _draw_panel(self, paused: bool = False, mode_label: str = "MANUEL") -> None:
        pygame = self._pygame
        pygame.draw.rect(
            self.screen, self.COLOR_PANEL, pygame.Rect(0, 0, self.board_width, self.PANEL_HEIGHT)
        )
        pygame.draw.line(
            self.screen,
            self.COLOR_CELL_EVEN,
            (0, self.PANEL_HEIGHT - 1),
            (self.board_width, self.PANEL_HEIGHT - 1),
        )

        # Score
        self.screen.blit(self.font_small.render("SCORE", True, self.COLOR_TEXT_MUTED), (16, 8))
        self.screen.blit(self.font.render(str(self.score), True, self.COLOR_ACCENT), (16, 22))

        # Record
        self.screen.blit(self.font_small.render("RECORD", True, self.COLOR_TEXT_MUTED), (96, 8))
        self.screen.blit(self.font.render(str(self.high_score), True, self.COLOR_TEXT), (96, 22))

        # État / Mode / Vitesse
        status = "PAUSE" if paused else f"{mode_label} | {self.fps} FPS"
        status_surf = self.font_small.render(status, True, self.COLOR_TEXT_MUTED)
        self.screen.blit(status_surf, (self.board_width - status_surf.get_width() - 16, 8))

        help_surf = self.font_small.render("P pause  +/- vitesse  R rejouer", True, self.COLOR_TEXT_MUTED)
        self.screen.blit(help_surf, (self.board_width - help_surf.get_width() - 16, 26))

    def _draw_overlay(self, title: str, subtitle: str) -> None:
        pygame = self._pygame
        overlay = pygame.Surface((self.board_width, self.board_height), pygame.SRCALPHA)
        overlay.fill(self.COLOR_OVERLAY)
        self.screen.blit(overlay, (0, self.PANEL_HEIGHT))

        title_surf = self.font_title.render(title, True, self.COLOR_TEXT)
        self.screen.blit(
            title_surf,
            (
                (self.board_width - title_surf.get_width()) // 2,
                self.PANEL_HEIGHT + self.board_height // 2 - 28,
            ),
        )

        sub_surf = self.font_small.render(subtitle, True, self.COLOR_TEXT_MUTED)
        self.screen.blit(
            sub_surf,
            (
                (self.board_width - sub_surf.get_width()) // 2,
                self.PANEL_HEIGHT + self.board_height // 2 + 12,
            ),
        )

    def render(
        self,
        paused: bool = False,
        waiting_start: bool = False,
        mode_label: str = "MANUEL",
    ) -> None:
        """Dessine la grille, la pomme, le serpent, le panneau et les écrans d'état."""
        if self.headless or self._pygame is None:
            return

        self.screen.fill(self.COLOR_BG)
        self._draw_grid()
        self._draw_apple()
        self._draw_snake()
        self._draw_panel(paused=paused, mode_label=mode_label)

        if self.game_over:
            title = "Victoire !" if self.apple is None else "Game Over"
            self._draw_overlay(title, "Espace ou R pour rejouer")
        elif waiting_start:
            self._draw_overlay("SNAKE-AI", "Appuyez sur une fleche pour commencer")
        elif paused:
            self._draw_overlay("Pause", "P pour reprendre")

        self._pygame.display.flip()

    def close(self) -> None:
        """Ferme proprement Pygame."""
        if not self.headless and self._pygame is not None:
            self._pygame.quit()


def run_manual_game(
    grid_width: int = DEFAULT_GRID_WIDTH,
    grid_height: int = DEFAULT_GRID_HEIGHT,
    fps: int = 10,
    agent: Optional[Any] = None,
    state_fn: Optional[Any] = None,
) -> None:
    """
    Lance une partie graphique jouable au clavier (ou pilotée par un agent IA).

    Contrôles :
        - Flèches : diriger le serpent
        - P       : pause / reprise
        - + / -   : ajuster la vitesse (FPS)
        - M       : basculer Manuel / IA (si un agent et state_fn sont fournis)
        - Espace/R: recommencer
        - Echap/Q : quitter
    """
    game = SnakeGame(
        grid_width=grid_width,
        grid_height=grid_height,
        fps=fps,
        headless=False,
    )
    pygame = game._pygame
    running = True
    paused = False
    ai_mode = agent is not None and state_fn is not None
    started = ai_mode
    pending_direction: Optional[Direction] = None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    game.fps = min(game.fps + 2, 60)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    game.fps = max(game.fps - 2, 2)
                elif event.key == pygame.K_m and agent is not None and state_fn is not None:
                    ai_mode = not ai_mode
                    started = True
                elif event.key in (pygame.K_r, pygame.K_SPACE) and (
                    game.game_over or event.key == pygame.K_r
                ):
                    game.reset()
                    pending_direction = None
                    paused = False
                    started = ai_mode
                elif not ai_mode:
                    if event.key == pygame.K_UP:
                        pending_direction = Direction.UP
                        started = True
                    elif event.key == pygame.K_DOWN:
                        pending_direction = Direction.DOWN
                        started = True
                    elif event.key == pygame.K_LEFT:
                        pending_direction = Direction.LEFT
                        started = True
                    elif event.key == pygame.K_RIGHT:
                        pending_direction = Direction.RIGHT
                        started = True

        if started and not game.game_over and not paused:
            if ai_mode:
                state = state_fn(game)
                action = agent.select_action(state)
                game.play_step(action=action, auto_render=False)
            else:
                game.play_step(direction=pending_direction, auto_render=False)
                pending_direction = None

        mode_label = "IA" if ai_mode else "MANUEL"
        game.render(paused=paused, waiting_start=not started, mode_label=mode_label)
        game.clock.tick(game.fps)

    game.close()


if __name__ == "__main__":
    run_manual_game()
