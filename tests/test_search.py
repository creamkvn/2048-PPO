import tkinter as tk

import numpy as np
import pytest

from agents import search
from agents.baselines import select_action
from agents.environment import move_boards
from evaluate import evaluate
from replay_ui import ReplayUI


def random_boards(count=500, seed=0):
    rng = np.random.default_rng(seed)
    boards = rng.integers(0, 16, (count, 4, 4), dtype=np.int8)
    boards[rng.random(boards.shape) < 0.3] = 0
    return boards


def test_packed_boards_match_the_game_rules():
    boards = random_boards()
    states = np.array([search.pack(board) for board in boards])
    np.testing.assert_array_equal(search.unpack(states).reshape(-1, 4, 4), boards)
    np.testing.assert_array_equal(
        search.unpack(search.transpose(states)).reshape(-1, 4, 4), boards.transpose(0, 2, 1))
    after = search._moves(states)
    for action in range(4):
        np.testing.assert_array_equal(
            search.unpack(after[action]).reshape(-1, 4, 4), move_boards(boards, action)[0])


def slow_value(board):
    """Direct per-cell version of board_value."""
    tiles = np.where(board > 0, 2.0 ** board, 0.0)
    value = sum((e - 1) * 2.0 ** e for e in board.ravel().astype(int) if e)
    for row in range(4):
        for column in range(4):
            for other in ((row, column + 1), (row + 1, column)):
                if max(other) > 3 or not board[row, column] or not board[other]:
                    continue
                low, high = sorted((tiles[row, column], tiles[other]))
                value += low if low == high else low / 2 if high == 2 * low else 0
    value *= 1 + 0.05 * (board == 0).sum()
    ranked = sorted(board.ravel(), reverse=True)
    if ranked[0] in board[0]:
        value *= 1.5
    for rank, bonus in enumerate((3, 1.2, 1.2)):
        if board[0, rank] != ranked[rank]:
            break
        value *= bonus
    return value


def slow_action_values(board, depth):
    """Plain recursive expectimax, without merging duplicate positions."""
    values = []
    for action in range(4):
        after = move_boards(board[None], action)[0][0]
        if (after == board).all():
            values.append(-np.inf)
        elif depth == 1:
            values.append(slow_value(after))
        else:
            empty = np.argwhere(after == 0)
            total = 0.0
            for cell in empty:
                for exponent, probability in ((1, 0.9), (2, 0.1)):
                    child = after.copy()
                    child[tuple(cell)] = exponent
                    best = max(slow_action_values(child, depth - 1))
                    total += probability * (best if np.isfinite(best) else 0.0)
            values.append(total / len(empty))
    return values


@pytest.mark.parametrize("depth", [1, 2])
def test_search_matches_plain_expectimax(depth):
    boards = random_boards(8, seed=3)
    boards[:2] = np.sort(boards[:2], axis=2)[:, :, ::-1]
    for board in boards:
        np.testing.assert_allclose(search.action_values(board, depth), slow_action_values(board, depth))


def test_search_matches_plain_expectimax_near_the_end_of_a_game():
    board = np.array([[8, 7, 5, 1], [6, 4, 3, 2], [5, 3, 2, 1], [1, 2, 1, 1]], dtype=np.int8)
    np.testing.assert_allclose(search.action_values(board, 3), slow_action_values(board, 3))


def test_search_keeps_the_largest_tile_in_the_corner():
    # Left (merging the 2s) keeps the corner; right and down give it up.
    board = np.array([[7, 6, 5, 0], [2, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int8)
    after = move_boards(board[None], int(search.action_values(board, 3).argmax()))[0][0]
    assert after[0, 0] == 7


def test_search_takes_the_winning_merge_and_rejects_bad_depth():
    board = np.array([[10, 10, 3, 1], [2, 3, 1, 4], [1, 2, 4, 3], [3, 1, 2, 5]], dtype=np.int8)
    legal = np.isfinite(search.action_values(board, 1))
    action = select_action("search", board, legal, np.random.default_rng(0), 2)
    assert move_boards(board[None], action)[0].max() == 11
    with pytest.raises(ValueError):
        search.action_values(board, 0)


def test_search_only_picks_legal_moves_and_repeats_by_seed():
    first = evaluate([123], baseline="search", search_depth=1)[0]
    second = evaluate([123], baseline="search", search_depth=1)[0]
    for key in ("score", "max_tile", "length"):
        assert first[key] == second[key]
    assert first["invalid_actions"] == 0


def test_search_playback_matches_evaluation():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display unavailable: {error}")
    root.withdraw()

    def policy(board, legal_mask, rng):
        return select_action("search", board, legal_mask, rng, 1)

    ui = ReplayUI(None, {}, "search", seed=123, animations=False, paused=True, root=root, policy=policy)
    expected = evaluate([123], baseline="search", search_depth=1)[0]
    for _ in range(2):
        while not ui.done and ui.moves < 10000:
            ui.step_once()
        assert (ui.game.score, ui.moves) == (expected["score"], expected["length"])
        ui.restart()
    ui.close()
