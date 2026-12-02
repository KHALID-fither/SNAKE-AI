"""Moteur du jeu Snake.

Deux modes d'utilisation :
  - Headless : la classe JeuSnake seule, sans affichage, pour entrainer les agents vite.
  - Pygame   : la fonction jouer(), pour jouer au clavier ou faire une demonstration.

Pygame n'est importe que dans les fonctions d'affichage : l'entrainement ne le charge
donc jamais et peut tourner sur une machine sans interface graphique.
"""

import random
import sys

TAILLE_CASE = 25
COLONNES = 20
LIGNES = 20
LARGEUR = COLONNES * TAILLE_CASE
HAUTEUR = LIGNES * TAILLE_CASE

HAUTEUR_PANNEAU = 48

FOND = (15, 17, 23)
PANNEAU = (22, 25, 33)
CASE_PAIRE = (24, 28, 37)
CASE_IMPAIRE = (20, 23, 31)
VERT_TETE = (110, 235, 150)
VERT_CORPS = (62, 190, 112)
VERT_QUEUE = (34, 120, 76)
OEIL = (15, 17, 23)
BLANC_OEIL = (245, 245, 245)
ROUGE_POMME = (235, 87, 87)
ROUGE_REFLET = (255, 160, 150)
TIGE = (120, 160, 90)
TEXTE = (235, 238, 245)
TEXTE_DOUX = (130, 140, 160)
ACCENT = (110, 235, 150)
VOILE = (10, 12, 17, 215)

HAUT = (0, -1)
BAS = (0, 1)
GAUCHE = (-1, 0)
DROITE = (1, 0)


class JeuSnake:
    """Etat et regles du jeu, sans aucun affichage."""

    def __init__(self, colonnes=COLONNES, lignes=LIGNES):
        self.colonnes = colonnes
        self.lignes = lignes
        self.reset()

    def reset(self):
        milieu_x = self.colonnes // 2
        milieu_y = self.lignes // 2
        self.serpent = [
            (milieu_x, milieu_y),
            (milieu_x - 1, milieu_y),
            (milieu_x - 2, milieu_y),
        ]
        self.direction = DROITE
        self.score = 0
        self.demarre = False
        self.termine = False
        self.pomme = self.nouvelle_pomme()

    def nouvelle_pomme(self):
        cases_libres = []
        for x in range(self.colonnes):
            for y in range(self.lignes):
                if (x, y) not in self.serpent:
                    cases_libres.append((x, y))
        if not cases_libres:
            return None
        return random.choice(cases_libres)

    def changer_direction(self, nouvelle):
        oppose = (-self.direction[0], -self.direction[1])
        if nouvelle != oppose:
            self.direction = nouvelle

    def avancer(self):
        if self.termine:
            return

        tete_x, tete_y = self.serpent[0]
        nouvelle_tete = (tete_x + self.direction[0], tete_y + self.direction[1])

        if self.collision(nouvelle_tete):
            self.termine = True
            return

        self.serpent.insert(0, nouvelle_tete)

        if nouvelle_tete == self.pomme:
            self.score += 1
            self.pomme = self.nouvelle_pomme()
        else:
            self.serpent.pop()

    def collision(self, case):
        x, y = case
        if x < 0 or x >= self.colonnes or y < 0 or y >= self.lignes:
            return True
        return case in self.serpent[:-1]


def case_vers_pixel(x, y):
    return x * TAILLE_CASE, y * TAILLE_CASE + HAUTEUR_PANNEAU


def melange(couleur_a, couleur_b, t):
    return (
        int(couleur_a[0] + (couleur_b[0] - couleur_a[0]) * t),
        int(couleur_a[1] + (couleur_b[1] - couleur_a[1]) * t),
        int(couleur_a[2] + (couleur_b[2] - couleur_a[2]) * t),
    )


def dessiner_grille(ecran, jeu):
    import pygame

    for x in range(jeu.colonnes):
        for y in range(jeu.lignes):
            couleur = CASE_PAIRE if (x + y) % 2 == 0 else CASE_IMPAIRE
            px, py = case_vers_pixel(x, y)
            pygame.draw.rect(ecran, couleur, pygame.Rect(px, py, TAILLE_CASE, TAILLE_CASE))


def dessiner_pomme(ecran, pomme):
    import pygame

    if pomme is None:
        return

    px, py = case_vers_pixel(pomme[0], pomme[1])
    centre_x = px + TAILLE_CASE // 2
    centre_y = py + TAILLE_CASE // 2

    pygame.draw.line(ecran, TIGE, (centre_x, centre_y - 8), (centre_x + 3, centre_y - 11), 2)
    pygame.draw.circle(ecran, ROUGE_POMME, (centre_x, centre_y + 1), TAILLE_CASE // 2 - 5)
    pygame.draw.circle(ecran, ROUGE_REFLET, (centre_x - 3, centre_y - 2), 2)


def dessiner_serpent(ecran, jeu):
    import pygame

    longueur = max(len(jeu.serpent) - 1, 1)

    for index in range(len(jeu.serpent) - 1, -1, -1):
        case_x, case_y = jeu.serpent[index]
        px, py = case_vers_pixel(case_x, case_y)

        if index == 0:
            couleur = VERT_TETE
            marge = 1
            arrondi = 9
        else:
            couleur = melange(VERT_CORPS, VERT_QUEUE, index / longueur)
            marge = 2 + int(2 * index / longueur)
            arrondi = 7

        rect = pygame.Rect(
            px + marge, py + marge, TAILLE_CASE - 2 * marge, TAILLE_CASE - 2 * marge
        )
        pygame.draw.rect(ecran, couleur, rect, border_radius=arrondi)

    dessiner_yeux(ecran, jeu)


def dessiner_yeux(ecran, jeu):
    import pygame

    tete_x, tete_y = jeu.serpent[0]
    px, py = case_vers_pixel(tete_x, tete_y)
    centre_x = px + TAILLE_CASE // 2
    centre_y = py + TAILLE_CASE // 2

    dx, dy = jeu.direction
    perp_x, perp_y = -dy, dx

    for signe in (1, -1):
        oeil_x = centre_x + dx * 4 + perp_x * 5 * signe
        oeil_y = centre_y + dy * 4 + perp_y * 5 * signe
        pygame.draw.circle(ecran, BLANC_OEIL, (oeil_x, oeil_y), 3)
        pygame.draw.circle(ecran, OEIL, (oeil_x + dx * 1, oeil_y + dy * 1), 1)


def dessiner_panneau(ecran, jeu, record, en_pause, vitesse, police, police_petite):
    import pygame

    pygame.draw.rect(ecran, PANNEAU, pygame.Rect(0, 0, LARGEUR, HAUTEUR_PANNEAU))
    pygame.draw.line(ecran, CASE_PAIRE, (0, HAUTEUR_PANNEAU - 1), (LARGEUR, HAUTEUR_PANNEAU - 1))

    libelle = police_petite.render("SCORE", True, TEXTE_DOUX)
    ecran.blit(libelle, (16, 8))
    valeur = police.render(str(jeu.score), True, ACCENT)
    ecran.blit(valeur, (16, 22))

    libelle = police_petite.render("RECORD", True, TEXTE_DOUX)
    ecran.blit(libelle, (96, 8))
    valeur = police.render(str(record), True, TEXTE)
    ecran.blit(valeur, (96, 22))

    etat = "PAUSE" if en_pause else "VITESSE " + str(vitesse)
    texte = police_petite.render(etat, True, TEXTE_DOUX)
    ecran.blit(texte, (LARGEUR - texte.get_width() - 16, 8))

    aide = police_petite.render("P pause   +/- vitesse", True, TEXTE_DOUX)
    ecran.blit(aide, (LARGEUR - aide.get_width() - 16, 26))


def dessiner_message(ecran, titre, sous_titre, police_titre, police_petite):
    import pygame

    voile = pygame.Surface((LARGEUR, HAUTEUR), pygame.SRCALPHA)
    voile.fill(VOILE)
    ecran.blit(voile, (0, HAUTEUR_PANNEAU))

    rendu = police_titre.render(titre, True, TEXTE)
    ecran.blit(
        rendu,
        ((LARGEUR - rendu.get_width()) // 2, HAUTEUR_PANNEAU + HAUTEUR // 2 - 28),
    )

    rendu = police_petite.render(sous_titre, True, TEXTE_DOUX)
    ecran.blit(
        rendu,
        ((LARGEUR - rendu.get_width()) // 2, HAUTEUR_PANNEAU + HAUTEUR // 2 + 8),
    )


def dessiner(ecran, jeu, polices, record, en_pause, vitesse):
    import pygame

    police, police_titre, police_petite = polices

    ecran.fill(FOND)
    dessiner_grille(ecran, jeu)
    dessiner_pomme(ecran, jeu.pomme)
    dessiner_serpent(ecran, jeu)
    dessiner_panneau(ecran, jeu, record, en_pause, vitesse, police, police_petite)

    if jeu.termine:
        dessiner_message(
            ecran, "Perdu", "Espace pour rejouer", police_titre, police_petite
        )
    elif not jeu.demarre:
        dessiner_message(
            ecran, "Snake", "Une fleche pour commencer", police_titre, police_petite
        )
    elif en_pause:
        dessiner_message(ecran, "Pause", "P pour reprendre", police_titre, police_petite)

    pygame.display.flip()


def jouer(vitesse=8):
    """Mode Pygame : partie jouable au clavier."""
    import pygame

    pygame.init()
    ecran = pygame.display.set_mode((LARGEUR, HAUTEUR + HAUTEUR_PANNEAU))
    pygame.display.set_caption("Snake")
    horloge = pygame.time.Clock()

    polices = (
        pygame.font.SysFont("arial", 22, bold=True),
        pygame.font.SysFont("arial", 34, bold=True),
        pygame.font.SysFont("arial", 12, bold=True),
    )

    jeu = JeuSnake()
    record = 0
    en_pause = False

    while True:
        for evenement in pygame.event.get():
            if evenement.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if evenement.type != pygame.KEYDOWN:
                continue

            if evenement.key == pygame.K_UP:
                jeu.changer_direction(HAUT)
                jeu.demarre = True
            elif evenement.key == pygame.K_DOWN:
                jeu.changer_direction(BAS)
                jeu.demarre = True
            elif evenement.key == pygame.K_LEFT:
                jeu.changer_direction(GAUCHE)
                jeu.demarre = True
            elif evenement.key == pygame.K_RIGHT:
                jeu.changer_direction(DROITE)
                jeu.demarre = True
            elif evenement.key == pygame.K_SPACE and jeu.termine:
                jeu.reset()
            elif evenement.key == pygame.K_p:
                en_pause = not en_pause
            elif evenement.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                vitesse = min(vitesse + 2, 30)
            elif evenement.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                vitesse = max(vitesse - 2, 2)
            elif evenement.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()

        if jeu.demarre and not jeu.termine and not en_pause:
            jeu.avancer()

        record = max(record, jeu.score)
        dessiner(ecran, jeu, polices, record, en_pause, vitesse)
        horloge.tick(vitesse)


if __name__ == "__main__":
    jouer()