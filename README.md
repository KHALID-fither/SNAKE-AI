# SNAKE-AI — Intelligent Learning Game

> **Statut du projet :** 🚧 En cours d'initialisation (Sprint 1) — Aucun module applicatif n'est encore opérationnel sur la branche `main`. Les architectures, interfaces, hyperparamètres et commandes décrits ci-dessous représentent les **spécifications cibles** du cahier des charges et restent à valider par l'équipe (`TODO`).

---

## Table des matières

1. [Présentation du projet](#1-présentation-du-projet)
2. [Contexte académique et problématique](#2-contexte-académique-et-problématique)
3. [Objectifs pédagogiques et techniques](#3-objectifs-pédagogiques-et-techniques)
4. [Présentation des quatre algorithmes](#4-présentation-des-quatre-algorithmes)
5. [Architecture générale du projet](#5-architecture-générale-du-projet)
6. [Structure des dossiers et fichiers](#6-structure-des-dossiers-et-fichiers)
7. [Technologies utilisées](#7-technologies-utilisées)
8. [Installation et configuration](#8-installation-et-configuration)
9. [Instructions d'exécution](#9-instructions-dexécution)
10. [Organisation de l'équipe et responsabilités](#10-organisation-de-léquipe-et-responsabilités)
11. [Méthode de collaboration GitHub](#11-méthode-de-collaboration-github)
12. [Tests et évaluation expérimentale](#12-tests-et-évaluation-expérimentale)
13. [Résultats expérimentaux](#13-résultats-expérimentaux)
14. [Perspectives d'amélioration](#14-perspectives-damélioration)

---

## 1. Présentation du projet

**SNAKE-AI — Intelligent Learning Game** est un projet universitaire de Master visant à concevoir, implémenter et comparer expérimentalement **quatre approches d'apprentissage par renforcement (Reinforcement Learning)** appliquées au jeu classique **Snake** :

1. **Tabular Q-Learning** (méthode tabulaire *Off-Policy*)
2. **SARSA** (méthode tabulaire *On-Policy*)
3. **Réseau de neurones « from scratch » avec NumPy** (sans framework de Deep Learning, avec rétropropagation analytique et vérification des gradients)
4. **Deep Q-Network (DQN) avec PyTorch** (apprentissage profond avec *Experience Replay* et *Target Network*)

Tous les agents sont conçus pour interagir avec un **environnement Snake commun** afin de garantir une comparaison méthodologiquement équitable et reproductible.

---

## 2. Contexte académique et problématique

- **Formation :** Master IGOV — Université Mohammed V, Faculté des Sciences de Rabat (2026/2027)
- **Module / Cours :** `TODO` *(préciser l'intitulé exact du module si souhaité)*
- **Encadrement :** Professeur encadrant (rôle de *Product Owner*) — `TODO` *(nom à compléter si souhaité)*
- **Méthodologie :** Agile Scrum en 4 Sprints (du 1er au 8 décembre 2026), 5 Epics et 36 tâches (`T01`–`T36`)

### Problématique scientifique

Dans un environnement séquentiel discret à récompenses éparses comme le jeu Snake, **comment se comparent les approches tabulaires classiques (Q-Learning, SARSA) et les méthodes par approximation de fonctions neuronales (réseau NumPy *from scratch* et DQN PyTorch)** en termes de :

- vitesse de convergence ;
- score moyen stabilisé et score maximal ;
- stabilité de l'apprentissage ;
- coût de calcul et complexité d'implémentation ?

---

## 3. Objectifs pédagogiques et techniques

### Objectifs pédagogiques

- Modéliser un problème décisionnel séquentiel sous forme de **Processus de Décision Markovien (MDP)** : espace d'états, espace d'actions, fonction de récompense et facteur d'actualisation.
- Comprendre concrètement les différences théoriques et empiriques entre apprentissage *Off-Policy* (Q-Learning) et *On-Policy* (SARSA).
- Maîtriser les fondements mathématiques des réseaux de neurones (propagation avant, fonction de coût, rétropropagation analytique, descente de gradient et *gradient checking*) sans recourir à un framework de différenciation automatique.
- Mettre en œuvre les mécanismes de stabilisation du Deep Reinforcement Learning (*Experience Replay* et *Target Network*).
- Conduire un protocole expérimental rigoureux, reproductible et défendable lors d'une soutenance de Master.

### Objectifs techniques

| Domaine | Objectif cible | Statut actuel |
| :--- | :--- | :--- |
| **Environnement** | Moteur Snake avec mode graphique Pygame (démo) et mode *Headless* (entraînement rapide) | ⏳ À implémenter |
| **Interface RL** | Contrat unifié `reset()` / `step(action)` commun aux 4 agents | ⏳ À valider et implémenter |
| **Agents tabulaires** | Implémentation de Q-Learning et SARSA avec politique ε-greedy | ⏳ À implémenter |
| **Réseau NumPy** | MLP en NumPy pur (aucun import PyTorch/TensorFlow/scikit-learn) validé par *gradient checking* | ⏳ À implémenter |
| **Agent DQN** | Réseau PyTorch avec *Replay Buffer* et *Target Network* | ⏳ À implémenter |
| **Expérimentation** | Script d'entraînement unifié, export CSV standardisé et notebook d'analyse comparative | ⏳ À implémenter |

---

## 4. Présentation des quatre algorithmes

> **Note :** Les hyperparamètres et architectures mentionnés ci-dessous correspondent aux **valeurs cibles du cahier des charges**. Ils feront l'objet d'une validation technique par l'équipe avant le gel expérimental (`TODO`).

| Algorithme | Famille | Politique | Approximation de Q | Mécanismes clés prévus | Fichier cible | Statut |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tabular Q-Learning** | Tabulaire (TD) | *Off-Policy* | Table Q (dictionnaire) | Équation de Bellman avec $\max_{a'} Q(s', a')$, politique ε-greedy | `q_learning.py` | ⏳ À implémenter |
| **SARSA** | Tabulaire (TD) | *On-Policy* | Table Q (dictionnaire) | Mise à jour via l'action effectivement suivie $Q(s', a')$, politique ε-greedy | `q_learning.py` | ⏳ À implémenter |
| **Neural Network (NumPy)** | Approximation neuronale | `TODO` *(à valider)* | MLP codé en NumPy pur | Initialisation He, perte MSE, rétropropagation analytique, *Gradient Checking* | `neural_net.py` | ⏳ À implémenter |
| **Deep Q-Network (DQN)** | Deep RL (PyTorch) | *Off-Policy* | Réseau `torch.nn.Module` | *Experience Replay* (buffer circulaire) + *Target Network* synchronisé périodiquement | `dqn.py` | ⏳ À implémenter |

### Spécifications cibles (à valider — `TODO`)

- **Q-Learning & SARSA :** $\alpha = 0.1$, $\gamma = 0.95$, $\varepsilon_{\text{initial}} = 1.0$, $\varepsilon_{\text{decay}} = 0.995$, $\varepsilon_{\text{min}} = 0.01$, entraînement cible sur $10\,000$ épisodes (`TODO` : confirmer les valeurs définitives et le plan d'étude de sensibilité).
- **Réseau NumPy pur :** architecture cible `11 → 64 (ReLU) → 32 (ReLU) → 3 (linéaire)`, contrainte stricte d'utilisation exclusive de `numpy`, validation des gradients par différences finies centrées ($h = 10^{-5}$, erreur relative attendue $< 10^{-5}$) (`TODO` : valider la topologie et l'optimiseur).
- **DQN PyTorch :** architecture cible `11 → 64 → 32 → 3`, taille de buffer cible $N = 100\,000$, mini-batch $B = 64$, synchronisation du *Target Network* tous les $C = 1\,000$ pas (`TODO` : valider le taux d'apprentissage, l'optimiseur et la fréquence de synchronisation).

---

## 5. Architecture générale du projet

Le projet repose sur une séparation claire entre le **moteur de jeu**, l'**interface MDP**, les **agents RL**, l'**orchestrateur d'entraînement** et l'**analyse expérimentale**. Voir [docs/ARCHITECTURE.md](https://www.google.com/search?q=docs/ARCHITECTURE.md) pour les contrats d'interface détaillés.

```text
+-------------------------------------------------------------------+
|                   train.py (Orchestrateur CLI)                    |
|         Sélection de l'agent · Boucle d'épisodes · Logs CSV       |
+---------------------------------+---------------------------------+
                                  |
             +--------------------+--------------------+
             |                                         |
             v                                         v
+----------------------------+           +----------------------------+
|      Agents RL (cibles)    |           |  environment.py (Interface)|
| - q_learning.py (Q / SARSA)| <-------> |  - reset() -> state        |
| - neural_net.py (NumPy)    |  contrat  |  - step(a) -> (s',r,d,info)|
| - dqn.py (PyTorch DQN)     |  commun   |  - Encodage état / Reward  |
+----------------------------+           +-------------+--------------+
                                                       |
                                                       v
                                         +----------------------------+
                                         |     game.py (Moteur Snake) |
                                         | - Mode Headless (rapide)   |
                                         | - Mode Pygame (visuel/démo)|
                                         +----------------------------+
                                                       |
                                                       v
                                         +----------------------------+
                                         | results/*.csv              |
                                         |   -> notebooks/analyse.ipynb
                                         +----------------------------+
```

### Contrat d'interface cible (`environment.py` — `TODO` : à valider)

- **Signature prévue :**
  - `state = env.reset()`
  - `next_state, reward, done, info = env.step(action)`
- **Modélisation MDP prévue dans le cahier des charges (`TODO` : à figer après validation Sprint 1) :**
  - **Grille :** `20 × 20` cases par défaut.
  - **Actions discrètes (3) :** `0` (tout droit), `1` (tourner à gauche), `2` (tourner à droite).
  - **Vecteur d'état (11 booléens, $2^{11} = 2\,048$ états) :** 3 indicateurs de danger immédiat (devant, gauche, droite), 4 indicateurs de direction courante (encodage *one-hot*) et 4 indicateurs de position relative de la pomme.
  - **Récompenses cibles :** `+10.0` (pomme mangée), `-10.0` (collision mur ou corps), `-0.01` (pas neutre pour limiter les boucles).

---

## 6. Structure des dossiers et fichiers

L'arborescence ci-dessous représente la **structure cible** définie dans le cahier des charges. Les fichiers de code seront ajoutés progressivement au fil des Sprints 1 à 4.

```text
SNAKE-AI/
├── README.md                 # Documentation officielle du projet (présent)
├── .gitignore                # Règles d'exclusion Python (présent)
├── requirements.txt          # TODO : Dépendances Python à créer et figer
├── game.py                   # [À implémenter] Moteur Snake (modes Headless et Pygame)
├── environment.py            # [À implémenter] Interface RL commune (reset / step, MDP)
├── q_learning.py             # [À implémenter] Agents Tabular Q-Learning et SARSA
├── neural_net.py             # [À implémenter] Réseau de neurones NumPy pur (from scratch)
├── dqn.py                    # [À implémenter] Agent Deep Q-Network PyTorch
├── train.py                  # [À implémenter] Script unifié d'entraînement et export CSV
├── tests/                    # [À implémenter] Suite de tests unitaires et de validation
│   ├── test_game.py          #   Tests du moteur Snake et des collisions
│   ├── test_env.py           #   Tests du contrat reset() / step() et des récompenses
│   ├── test_q_learning.py    #   Tests Q-Learning et SARSA
│   ├── test_grad.py          #   Vérification des gradients (différences finies < 1e-5)
│   └── test_dqn.py           #   Tests Replay Buffer, Target Network et forward DQN
├── results/                  # [À générer] Fichiers CSV des campagnes d'entraînement
│   └── ...                   #   results_qlearning.csv, results_sarsa.csv, etc.
├── notebooks/                # [À implémenter] Analyse exploratoire et comparative
│   └── analyse.ipynb         #   Courbes d'apprentissage, tableaux comparatifs, figures
└── docs/                     # Documentation technique, rapport et soutenance
    └── ARCHITECTURE.md       #   Contrats d'interface et décisions architecturales
```

> **`TODO` :** Mettre à jour cette arborescence si l'équipe ajoute des dossiers supplémentaires (ex. `models/` pour les poids entraînés).

---

## 7. Technologies utilisées

| Catégorie | Technologie envisagée | Rôle prévu dans le projet | Statut / Version |
| :--- | :--- | :--- | :--- |
| **Langage** | Python | Développement de l'ensemble des modules | `TODO` *(ex. 3.10+ à confirmer)* |
| **Moteur graphique** | Pygame | Interface visuelle Snake (jeu manuel et démonstration IA) | `TODO` *(version à figer)* |
| **Calcul numérique** | NumPy | Vecteurs d'état et réseau de neurones *from scratch* | `TODO` *(version à figer)* |
| **Deep Learning** | PyTorch | Implémentation du Deep Q-Network (DQN) | `TODO` *(CPU/CUDA et version à figer)* |
| **Analyse & Visualisation** | Pandas, Matplotlib, Jupyter | Exploitation des CSV et génération des courbes | `TODO` *(versions à figer)* |
| **Tests** | `pytest` ou `unittest` | Tests unitaires, intégration et *gradient checking* | `TODO` *(framework à choisir)* |
| **Gestion de version & projet** | Git, GitHub, Jira | Collaboration par branches/PR et suivi Scrum | Actif |

---

## 8. Installation et configuration

> **`TODO` :** Cette procédure sera finalisée dès la création du fichier `requirements.txt` et la validation de la version de Python par l'équipe.

### Prérequis (à confirmer)

- Git installé sur le poste de travail
- Python `TODO` *(ex. Python 3.10 ou supérieur recommandé)*
- Accès autorisé au dépôt privé GitHub

### Étapes d'installation prévues

```bash
# 1. Cloner le dépôt
git clone https://github.com/KHALID-fither/SNAKE-AI.git
cd SNAKE-AI

# 2. Créer et activer un environnement virtuel
python -m venv .venv
# Sur Linux / macOS :
source .venv/bin/activate
# Sur Windows (PowerShell) :
.venv\Scripts\Activate.ps1

# 3. Installer les dépendances (TODO : à exécuter une fois requirements.txt créé)
pip install -r requirements.txt
```

> **`TODO` :** Préciser ici les instructions spécifiques d'installation de PyTorch (CPU uniquement vs support GPU/CUDA) une fois le choix arrêté par l'équipe.

---

## 9. Instructions d'exécution

> **Important :** Les scripts `game.py` et `train.py` ne sont pas encore implémentés sur `main`. Les commandes ci-dessous sont des **exemples indicatifs** correspondant à la cible du projet et devront être remplacées par l'interface CLI réellement implémentée (`TODO`).

### Mode jeu manuel ou démonstration visuelle (`TODO`)

```bash
# TODO : Remplacer par la commande exacte une fois game.py implémenté
python game.py
```

### Entraînement des agents (`TODO`)

```bash
# TODO : Confirmer les noms exacts des arguments CLI dans train.py
python train.py --agent qlearning --episodes 10000
python train.py --agent sarsa --episodes 10000
python train.py --agent nn_numpy --episodes 10000
python train.py --agent dqn --episodes 10000
```

### Analyse des résultats (`TODO`)

```bash
# TODO : Lancer le notebook une fois les fichiers CSV générés dans results/
jupyter notebook notebooks/analyse.ipynb
```

---

## 10. Organisation de l'équipe et responsabilités

Le projet est conduit par une équipe de quatre étudiants selon la méthodologie **Scrum**, avec le professeur encadrant comme *Product Owner*.

| Membre | Rôle Scrum | Responsabilités techniques | Modules principaux cibles |
| :--- | :--- | :--- | :--- |
| **Zineb** | Scrum Master & Développeuse | Moteur Snake Pygame, mode *Headless*, représentation d'état et interface RL | `game.py`, `environment.py` |
| **Yassin** | Développeur / Référent Technique | Algorithmes tabulaires Q-Learning et SARSA, politique ε-greedy, étude des hyperparamètres | `q_learning.py` |
| **Hamza** | Développeur | Réseau de neurones NumPy pur (*forward*, MSE, rétropropagation) et *Gradient Checking* | `neural_net.py`, `tests/test_grad.py` |
| **Elissaoui** | Développeur | Deep Q-Network PyTorch, script CLI d'entraînement, journalisation CSV et analyse comparative | `dqn.py`, `train.py`, `notebooks/analyse.ipynb` |
| **Professeur** | Product Owner | Définition des exigences, validation des Sprints et évaluation finale | Validation des livrables |

### Découpage prévu en 4 Sprints (1er – 8 décembre 2026)

| Sprint | Période | Objectif principal | Livrables cibles |
| :--- | :--- | :--- | :--- |
| **Sprint 1 — Fondations** | 1–2 déc. 2026 | Moteur Snake, interface RL commune, agent aléatoire, export CSV | `game.py`, `environment.py`, socle CSV |
| **Sprint 2 — Apprentissage classique** | 3–4 déc. 2026 | Q-Learning opérationnel, mode *Headless*, *forward*/MSE NumPy, `train.py` | `q_learning.py`, début `neural_net.py`, `train.py` |
| **Sprint 3 — Réseaux de neurones** | 5–6 déc. 2026 | Rétropropagation NumPy + *Gradient Checking*, SARSA, DQN complet | `neural_net.py`, SARSA, `dqn.py` |
| **Sprint 4 — Évaluation & soutenance** | 7–8 déc. 2026 | Campagnes expérimentales, analyse comparative, rapport et soutenance | `analyse.ipynb`, rapport, présentation |

---

## 11. Méthode de collaboration GitHub

### Organisation des branches

Le dépôt suit un workflow à deux branches permanentes (`main`, `develop`) et des branches fonctionnelles par module :

| Branche | Rôle | Responsable principal | Intégration |
| :--- | :--- | :--- | :--- |
| `main` | Version stable validée en fin de Sprint | Équipe (validation PR) | Reçoit `develop` en fin de Sprint |
| `develop` | Branche d'intégration commune | Équipe | Reçoit les PR des branches `feature/*` |
| `feature/environment` | Moteur Snake (`game.py`) et interface RL (`environment.py`) | Zineb | PR vers `develop` |
| `feature/q-learning` | Agents Q-Learning et SARSA (`q_learning.py`) | Yassin | PR vers `develop` |
| `feature/neural-network` | Réseau de neurones NumPy pur (`neural_net.py`, `test_grad.py`) | Hamza | PR vers `develop` |
| `feature/dqn` | Agent DQN PyTorch (`dqn.py`), `train.py` et analyse (`TODO` : ou branche dédiée) | Elissaoui | PR vers `develop` |

### Règles d'intégration

1. Ne jamais pousser de code directement sur `main`.
2. Mettre régulièrement sa branche `feature/*` à jour depuis `develop` (`git pull origin develop`), en particulier après la fusion de `feature/environment`.
3. Ouvrir une **Pull Request vers `develop`** à chaque jalon fonctionnel (avec revue d'au moins un pair et tests verts).
4. Fusionner `develop` dans `main` via Pull Request à la validation de chaque Sprint.

### Critères de validation (*Definition of Done*)

Une tâche est considérée comme terminée lorsque les 6 conditions suivantes sont réunies :

1. Le code s'exécute sans erreur ni exception.
2. Un test unitaire ou script de vérification est exécuté avec succès.
3. Une revue de code croisée est approuvée par un pair.
4. La branche est fusionnée sans conflit dans `develop` (puis `main` en fin de Sprint).
5. Les métriques, hyperparamètres et logs CSV associés sont documentés.
6. Les résultats et explications sont prêts pour le rapport et la soutenance.

> **`TODO` :** Confirmer l'activation de la protection de branche sur `main`/`develop`, la convention de messages de commit et la licence du dépôt.

---

## 12. Tests et évaluation expérimentale

### Stratégie de tests (cible)

| Type de test | Périmètre prévu | Critère de validation cible | Statut |
| :--- | :--- | :--- | :--- |
| **Tests moteur** | Déplacements, apparition des pommes, collisions mur/corps, interdiction du demi-tour | Comportement déterministe sans exception | ⏳ À implémenter |
| **Tests interface RL** | Formats de sortie de `reset()` et `step(action)`, dimensions du vecteur d'état, récompenses | Respect strict du contrat commun | ⏳ À implémenter |
| **Gradient Checking** | Comparaison gradients analytiques vs différences finies centrées ($h = 10^{-5}$) sur `neural_net.py` | Erreur relative $< 10^{-5}$ | ⏳ À implémenter |
| **Tests DQN** | Formes des tenseurs, remplissage/échantillonnage du *Replay Buffer*, copie des poids du *Target Network* | Mise à jour sans divergence immédiate | ⏳ À implémenter |
| **Tests d'intégration** | Exécution complète d'épisodes courts pour chaque agent via `train.py` et vérification du CSV | Fichier CSV valide et non vide | ⏳ À implémenter |

```bash
# TODO : Mettre à jour selon le framework choisi (pytest ou unittest)
pytest tests/
```

### Protocole d'évaluation expérimentale (cible — `TODO` : à valider)

- **Journalisation CSV standardisée :** chaque agent devra exporter ses traces dans `results/` (`results_qlearning.csv`, `results_sarsa.csv`, `results_nn_numpy.csv`, `results_dqn.csv`) selon le schéma cible :
  `episode,score,reward_cumulee,duree_pas,epsilon,loss`
- **Métriques comparées :** score maximal, score moyen glissant sur 100 épisodes, récompense cumulée, durée moyenne des épisodes (en pas), temps d'entraînement, stabilité (écart-type) et évolution de `epsilon` et `loss`.
- **Reproductibilité (`TODO`) :** définir la gestion des graines aléatoires (*seeds*) et le nombre d'exécutions indépendantes par algorithme.

---

## 13. Résultats expérimentaux

> **Section à compléter (`TODO`)** — Aucune expérience n'a encore été exécutée à ce stade du projet. Les résultats réels issus des fichiers `results/*.csv` et les graphiques générés par `notebooks/analyse.ipynb` seront ajoutés ici lors du Sprint 4.

### Tableau comparatif (à remplir après les expériences)

| Algorithme | Épisodes | Score moyen stabilisé (100 derniers ép.) | Score maximal | Écart-type | Épisode de convergence | Temps total d'entraînement | Fichier CSV source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tabular Q-Learning** | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `results/results_qlearning.csv` |
| **SARSA** | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `results/results_sarsa.csv` |
| **Neural Network (NumPy)** | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `results/results_nn_numpy.csv` |
| **Deep Q-Network (DQN)** | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `results/results_dqn.csv` |

### Analyses attendues (`TODO`)

- Courbes d'évolution du score moyen glissant (fenêtre de 100 épisodes) pour les 4 agents.
- Courbes de décroissance d'exploration ($\varepsilon$) et de fonction de perte (*loss*).
- Étude de sensibilité sur les hyperparamètres ($\alpha$, $\gamma$, $\varepsilon$) et analyse critique des compromis observés.

---

## 14. Perspectives d'amélioration

Pistes d'évolution envisageables au-delà du périmètre initial des quatre sprints :

- **Représentation d'état enrichie :** passage d'un vecteur de 11 booléens à une représentation spatiale de la grille complète (vision par couches convolutives / CNN) pour mieux anticiper les pièges créés par le corps du serpent.
- **Extensions de DQN :** implémentation de *Double DQN* (réduction de la surestimation des valeurs Q), *Dueling DQN* ou *Prioritized Experience Replay*.
- **Autres familles d'algorithmes :** comparaison avec des méthodes *Policy Gradient* ou *Actor-Critic* (REINFORCE, A2C, PPO).
- **Industrialisation expérimentale :** ajout de fichiers de configuration YAML/JSON pour les hyperparamètres, suivi automatisé des expériences et exécution multi-graines (*multi-seed*) pour renforcer la robustesse statistique.

---

## Licence

`TODO` — Projet académique privé. Définir la licence (ou mentionner « Usage académique uniquement ») avant toute publication publique du dépôt.
