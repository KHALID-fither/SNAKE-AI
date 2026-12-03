"""
Script d'entraînement CLI pour le projet SNAKE-AI.

Permet de lancer l'entraînement d'un agent RL connecté à SnakeEnv et d'exporter
les métriques d'épisode au format CSV dans results/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Optional

from dqn import DQNAgent
from environment import SnakeEnv


CSV_HEADER = [
    "episode",
    "score",
    "reward_cumulee",
    "duree_pas",
    "epsilon",
    "loss",
]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Entraînement des agents RL sur SNAKE-AI."
    )
    parser.add_argument(
        "--agent",
        type=str,
        choices=["qlearning", "sarsa", "nn_numpy", "dqn"],
        default="dqn",
        help="Algorithme RL à entraîner (défaut : dqn).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="Nombre d'épisodes d'entraînement (défaut : 500).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Exécute l'environnement sans fenêtre graphique Pygame.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Chemin du fichier CSV de sortie (défaut : results/<agent>_training.csv).",
    )
    return parser.parse_args(argv)


def train_dqn(
    episodes: int,
    headless: bool,
    output_path: Path,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 0.995,
) -> None:
    """Exécute la boucle d'entraînement DQN sur SnakeEnv et journalise en CSV."""
    env = SnakeEnv(headless=headless)
    agent = DQNAgent(state_dim=11, action_dim=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epsilon = epsilon_start

    with output_path.open(mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_HEADER)

        for episode in range(1, episodes + 1):
            state = env.reset()
            done = False
            reward_cumulee = 0.0
            duree_pas = 0
            episode_losses: List[float] = []
            score = 0

            while not done:
                action = agent.select_action(state, epsilon=epsilon)
                next_state, reward, done, info = env.step(action)

                agent.store_transition(state, action, reward, next_state, done)
                loss = agent.train_step()
                if loss is not None:
                    episode_losses.append(loss)

                state = next_state
                reward_cumulee += float(reward)
                duree_pas += 1

                if isinstance(info, dict) and "score" in info:
                    score = int(info["score"])

            mean_loss = (
                sum(episode_losses) / len(episode_losses) if episode_losses else 0.0
            )

            writer.writerow(
                [
                    episode,
                    score,
                    round(reward_cumulee, 4),
                    duree_pas,
                    round(epsilon, 6),
                    round(mean_loss, 6),
                ]
            )

            if episode % 10 == 0 or episode == episodes:
                print(
                    f"[DQN] Épisode {episode}/{episodes} | "
                    f"Score: {score} | Reward: {reward_cumulee:.2f} | "
                    f"Pas: {duree_pas} | Epsilon: {epsilon:.3f} | Loss: {mean_loss:.4f}"
                )

            epsilon = max(epsilon_end, epsilon * epsilon_decay)


def main(argv: Optional[List[str]] = None) -> None:
    """Point d'entrée principal du script d'entraînement."""
    args = parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("Le nombre d'épisodes (--episodes) doit être positif.")

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("results") / f"{args.agent}_training.csv"
    )

    if args.agent == "dqn":
        train_dqn(
            episodes=args.episodes,
            headless=args.headless,
            output_path=output_path,
        )
    else:
        raise NotImplementedError(
            f"L'intégration de l'agent '{args.agent}' dans train.py sera "
            "activée après fusion de son module dédié sur develop."
        )


if __name__ == "__main__":
    main()