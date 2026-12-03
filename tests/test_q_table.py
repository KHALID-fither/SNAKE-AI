"""Tests unitaires pour la structure QTable (SNAKE-17 / T12)."""

from pathlib import Path

import numpy as np
import pytest

from q_learning import NUM_ACTIONS, NUM_STATES, STATE_SIZE, QTable


class TestStateEncoding:
    """Vérifie la bijection et la robustesse de l'encodage d'état sur 11 bits."""

    def test_bijection_over_all_2048_states(self) -> None:
        """Tous les 2048 indices doivent être bijectifs avec decode -> encode."""
        seen_indices: set[int] = set()
        for expected_idx in range(NUM_STATES):
            state = QTable.decode_state(expected_idx)
            assert len(state) == STATE_SIZE
            encoded_idx = QTable.encode_state(state)
            assert encoded_idx == expected_idx
            seen_indices.add(encoded_idx)

        assert len(seen_indices) == NUM_STATES

    def test_encoding_accepts_list_tuple_and_numpy_array(self) -> None:
        """Une même configuration doit donner le même indice quel que soit le conteneur."""
        state_bools = [True, False, True, False, True, False, False, True, False, False, True]
        state_ints = [int(b) for b in state_bools]
        state_tuple = tuple(state_bools)
        state_np_bool = np.array(state_bools, dtype=bool)
        state_np_int = np.array(state_ints, dtype=np.int64)

        ref_idx = QTable.encode_state(state_bools)
        assert QTable.encode_state(state_ints) == ref_idx
        assert QTable.encode_state(state_tuple) == ref_idx
        assert QTable.encode_state(state_np_bool) == ref_idx
        assert QTable.encode_state(state_np_int) == ref_idx

    def test_encoding_boundary_states(self) -> None:
        """Vérifie les bornes [False]*11 -> 0 et [True]*11 -> 2047."""
        assert QTable.encode_state([False] * STATE_SIZE) == 0
        assert QTable.encode_state([True] * STATE_SIZE) == NUM_STATES - 1

    @pytest.mark.parametrize(
        "invalid_state",
        [
            [False] * 10,  # Trop court
            [False] * 12,  # Trop long
            [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],  # Valeur hors {0, 1}
            [0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0],  # Valeur négative
            [0.5] + [0] * 10,  # Flottant non binaire
            ["1"] + [0] * 10,  # Chaîne de caractères
        ],
    )
    def test_encoding_rejects_invalid_states(self, invalid_state: list) -> None:
        """Les états mal formés doivent lever une ValueError."""
        with pytest.raises(ValueError):
            QTable.encode_state(invalid_state)


class TestQTableInitializationAndAccess:
    """Vérifie l'initialisation à 0.0 et l'isolation lecture/écriture."""

    def test_initial_values_are_zero_for_all_actions(self) -> None:
        """Tout nouvel état doit être initialisé à [0.0, 0.0, 0.0]."""
        q_table = QTable()
        assert q_table.shape == (NUM_STATES, NUM_ACTIONS)
        assert q_table.visited_states_count == 0

        sample_states = [
            [False] * STATE_SIZE,
            [True] * STATE_SIZE,
            [True, False, False, False, True, False, False, True, False, False, False],
        ]
        for state in sample_states:
            q_values = q_table.get_q_values(state)
            assert q_values.shape == (NUM_ACTIONS,)
            assert q_values.dtype == np.float64
            assert np.array_equal(q_values, np.array([0.0, 0.0, 0.0]))
            for action in range(NUM_ACTIONS):
                assert q_table.get_q(state, action) == 0.0

        # La simple lecture ne doit pas incrémenter le compteur d'états visités
        assert q_table.visited_states_count == 0

    def test_read_write_without_side_effects_between_states(self) -> None:
        """Modifier un couple (état, action) ne doit affecter aucun autre état ni action."""
        q_table = QTable()
        state_a = [True, False, False, True, False, False, False, True, False, False, False]
        state_b = [False, True, False, False, True, False, False, False, True, False, False]

        q_table.set_q(state_a, 0, 5.25)
        q_table.set_q(state_a, 2, -3.5)
        q_table.set_q(state_b, 1, 9.75)

        assert q_table.get_q(state_a, 0) == pytest.approx(5.25)
        assert q_table.get_q(state_a, 1) == pytest.approx(0.0)
        assert q_table.get_q(state_a, 2) == pytest.approx(-3.5)

        assert q_table.get_q(state_b, 0) == pytest.approx(0.0)
        assert q_table.get_q(state_b, 1) == pytest.approx(9.75)
        assert q_table.get_q(state_b, 2) == pytest.approx(0.0)

        state_c = [False] * STATE_SIZE
        assert np.array_equal(q_table.get_q_values(state_c), np.zeros(NUM_ACTIONS))

        assert q_table.visited_states_count == 2
        assert q_table.is_visited(state_a) is True
        assert q_table.is_visited(state_b) is True
        assert q_table.is_visited(state_c) is False

    def test_get_q_values_returns_defensive_copy(self) -> None:
        """Modifier le tableau retourné par get_q_values ne doit pas altérer la table interne."""
        q_table = QTable()
        state = [False, False, True, False, False, True, False, False, False, True, False]

        q_values = q_table.get_q_values(state)
        q_values[0] = 999.0

        assert q_table.get_q(state, 0) == 0.0

    @pytest.mark.parametrize("invalid_action", [-1, 3, 99, True, "0"])
    def test_invalid_action_raises_value_error(self, invalid_action) -> None:
        """Une action hors {0, 1, 2} doit lever une ValueError."""
        q_table = QTable()
        state = [False] * STATE_SIZE

        with pytest.raises(ValueError):
            q_table.get_q(state, invalid_action)
        with pytest.raises(ValueError):
            q_table.set_q(state, invalid_action, 1.0)

    @pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_q_value_raises_value_error(self, invalid_value: float) -> None:
        """Les valeurs NaN ou infinies doivent être rejetées."""
        q_table = QTable()
        state = [False] * STATE_SIZE

        with pytest.raises(ValueError):
            q_table.set_q(state, 0, invalid_value)


class TestQTablePersistence:
    """Vérifie la sauvegarde et le chargement exacts de la table Q."""

    def test_save_and_load_exact_roundtrip(self, tmp_path: Path) -> None:
        """Une table sauvegardée puis rechargée doit être strictement identique."""
        q_table = QTable()
        state_1 = [True, False, False, False, True, False, False, True, False, False, False]
        state_2 = [False, True, True, False, False, False, True, False, True, False, True]

        q_table.set_q(state_1, 0, 12.3456789)
        q_table.set_q(state_1, 1, -0.01)
        q_table.set_q(state_2, 2, -10.0)

        save_path = q_table.save(tmp_path / "models" / "q_table_test")
        assert save_path.exists()
        assert save_path.suffix == ".npz"

        loaded = QTable.load(save_path)
        assert loaded.shape == q_table.shape
        assert loaded.visited_states_count == 2
        assert loaded.is_visited(state_1) is True
        assert loaded.is_visited(state_2) is True

        assert np.array_equal(loaded.get_q_values(state_1), q_table.get_q_values(state_1))
        assert np.array_equal(loaded.get_q_values(state_2), q_table.get_q_values(state_2))
        assert np.array_equal(
            loaded.get_q_values([False] * STATE_SIZE),
            np.zeros(NUM_ACTIONS),
        )

    def test_load_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        """Charger un fichier inexistant doit lever FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            QTable.load(tmp_path / "inexistant.npz")