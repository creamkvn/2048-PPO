import numpy as np

from game2048 import (
    DOWN, LEFT, RIGHT, UP,
    Game2048, Vec2048,
    legal_moves, move_boards, one_hot, random_legal_actions, slide_row_left,
)


def exps(values):
    """Tile values (0, 2, 4, ...) -> exponents (0, 1, 2, ...)."""
    values = np.asarray(values)
    return np.where(values > 0, np.log2(np.maximum(values, 1)), 0).astype(np.int8)


def slide(values):
    row, score, log = slide_row_left(list(exps(values)))
    return [0 if e == 0 else 2 ** int(e) for e in row], score, log


# -- merge rules --------------------------------------------------------------
def test_simple_merge():
    assert slide([2, 2, 0, 0]) == ([4, 0, 0, 0], 4, 2)


def test_four_equal_tiles_make_two_pairs():
    assert slide([2, 2, 2, 2]) == ([4, 4, 0, 0], 8, 4)


def test_three_equal_tiles_merge_leftmost_pair():
    assert slide([2, 2, 2, 0]) == ([4, 2, 0, 0], 4, 2)


def test_tile_merges_only_once_per_move():
    assert slide([4, 2, 2, 0]) == ([4, 4, 0, 0], 4, 2)
    assert slide([2, 2, 4, 0]) == ([4, 4, 0, 0], 4, 2)


def test_merge_across_gap():
    assert slide([2, 0, 0, 2]) == ([4, 0, 0, 0], 4, 2)


def test_no_merge_for_different_tiles():
    assert slide([2, 4, 2, 4]) == ([2, 4, 2, 4], 0, 0)


def test_large_merge_score():
    assert slide([1024, 1024, 0, 0]) == ([2048, 0, 0, 0], 2048, 11)


# -- directions ---------------------------------------------------------------
BOARD = exps([
    [2, 0, 0, 2],
    [0, 4, 0, 0],
    [2, 0, 0, 0],
    [0, 4, 0, 8],
])


def moved(action):
    new, score, _ = move_boards(BOARD[None], action)
    return (2 ** new[0].astype(int)) * (new[0] > 0), int(score[0])


def test_left():
    board, score = moved(LEFT)
    assert board.tolist() == [[4, 0, 0, 0], [4, 0, 0, 0], [2, 0, 0, 0], [4, 8, 0, 0]]
    assert score == 4


def test_right():
    board, score = moved(RIGHT)
    assert board.tolist() == [[0, 0, 0, 4], [0, 0, 0, 4], [0, 0, 0, 2], [0, 0, 4, 8]]
    assert score == 4


def test_up():
    board, score = moved(UP)
    assert board.tolist() == [[4, 8, 0, 2], [0, 0, 0, 8], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert score == 12


def test_down():
    board, score = moved(DOWN)
    assert board.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2], [4, 8, 0, 8]]
    assert score == 12


# -- legal moves and game over ------------------------------------------------
def test_legal_moves_in_corner():
    board = exps([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    assert legal_moves(board)[0].tolist() == [False, True, False, True]  # L R U D


def test_full_board_with_no_merges_is_game_over():
    board = exps([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert not legal_moves(board).any()


def test_game_ends_when_last_move_fills_board():
    # Only LEFT and RIGHT are legal; both merge the two 2s. After LEFT the new
    # tile fills the last cell with a 2 or a 4, and neither can merge with its
    # neighbours (16 and 128), so the game is over.
    board = exps([[2, 2, 8, 16], [16, 32, 64, 128], [2, 4, 8, 16], [16, 32, 64, 128]])
    game = Game2048(loss_penalty=5.0)
    game.reset(seed=0)
    game.set_board(board)
    assert game.legal_mask().tolist() == [True, True, False, False]
    _, reward, terminated, truncated, info = game.step(LEFT)
    assert terminated and not truncated
    assert reward == 4 - 5.0
    assert info["final_score"] == 4 and info["final_max_tile"] == 128


# -- spawning -----------------------------------------------------------------
def test_reset_gives_two_tiles():
    env = Vec2048(num_envs=500, seed=1)
    boards, _ = env.reset()
    assert ((boards > 0).sum(axis=(1, 2)) == 2).all()
    assert set(np.unique(boards)) <= {0, 1, 2}


def test_spawn_is_one_tile_in_an_empty_cell():
    env = Vec2048(num_envs=200, seed=2)
    _, info = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(50):
        before = env.boards.copy()
        actions = random_legal_actions(info["legal_mask"], rng)
        after_move = np.stack([move_boards(before[i:i + 1], a)[0][0] for i, a in enumerate(actions)])
        boards, _, term, trunc, info = env.step(actions)
        alive = ~(term | trunc)                       # finished games were reset
        diff = boards[alive] != after_move[alive]
        assert (diff.sum(axis=(1, 2)) == 1).all()     # exactly one new tile
        assert (after_move[alive][diff] == 0).all()   # in a cell that was empty
        assert np.isin(boards[alive][diff], [1, 2]).all()


def test_four_tile_rate_is_about_ten_percent():
    env = Vec2048(num_envs=20000, seed=3)
    boards, _ = env.reset()
    tiles = boards[boards > 0]
    assert abs((tiles == 2).mean() - 0.1) < 0.01


def test_spawn_cell_is_uniform():
    env = Vec2048(num_envs=40000, seed=4)
    boards, _ = env.reset()
    share = (boards > 0).mean(axis=0)                 # each cell: 2/16 = 0.125
    assert np.abs(share - 0.125).max() < 0.01


# -- invalid moves ------------------------------------------------------------
CORNER = exps([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])


def test_invalid_move_raises_by_default():
    game = Game2048()
    game.reset(seed=0)
    game.set_board(CORNER)
    try:
        game.step(LEFT)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_invalid_move_penalty_and_truncation():
    game = Game2048(invalid_move="penalty", invalid_penalty=2.0, max_invalid_streak=3)
    game.reset(seed=0)
    game.set_board(CORNER)
    for i in range(3):
        board, reward, terminated, truncated, info = game.step(LEFT)
        assert reward == -2.0 and not info["valid"] and not terminated
        assert (board == CORNER).all()                # nothing moved or spawned
        assert truncated == (i == 2)


# -- rewards ------------------------------------------------------------------
MERGE = exps([[4, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])


def reward_for(mode, **kwargs):
    game = Game2048(reward_mode=mode, **kwargs)
    game.reset(seed=0)
    game.set_board(MERGE)
    return game.step(LEFT)[1]


def test_score_reward():
    assert reward_for("score") == 8.0


def test_log_reward():
    assert reward_for("log") == 3.0                   # log2(8)


def test_shaped_reward():
    # 14 empty cells before; after the merge and the spawn there are still 14.
    expected = 3.0 + 0.99 * 0.1 * 14 - 0.1 * 14
    assert abs(reward_for("shaped", shaping_weight=0.1, gamma=0.99) - expected) < 1e-6


# -- bookkeeping --------------------------------------------------------------
def test_same_seed_gives_same_games():
    def run(seed):
        env = Vec2048(num_envs=8, seed=seed)
        _, info = env.reset()
        rng = np.random.default_rng(99)
        total = 0.0
        for _ in range(300):
            boards, reward, _, _, info = env.step(random_legal_actions(info["legal_mask"], rng))
            total += reward.sum()
        return boards, total

    a, b, c = run(5), run(5), run(6)
    assert (a[0] == b[0]).all() and a[1] == b[1]
    assert not (a[0] == c[0]).all()


def test_score_matches_sum_of_rewards_and_auto_reset_works():
    env = Vec2048(num_envs=32, reward_mode="score", seed=7)
    _, info = env.reset()
    rng = np.random.default_rng(0)
    running = np.zeros(32)
    finished_games = 0
    for _ in range(1500):
        boards, reward, term, trunc, info = env.step(random_legal_actions(info["legal_mask"], rng))
        running += reward
        done = term | trunc
        assert (info["final_score"][done] == running[done]).all()
        assert (info["final_max_tile"][done] >= 8).all()
        # a game that just ended has already been replaced by a fresh board
        assert ((boards[done] > 0).sum(axis=(1, 2)) == 2).all()
        assert info["legal_mask"].any(axis=1).all()
        running[done] = 0
        finished_games += done.sum()
    assert finished_games > 100


def test_one_hot():
    board = exps([[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2048]])
    encoded = one_hot(board)
    assert encoded.shape == (16, 4, 4) and encoded.dtype == np.float32
    assert (encoded.sum(axis=0) == 1).all()           # one channel per cell
    assert encoded[1, 0, 0] == 1 and encoded[2, 1, 1] == 1 and encoded[11, 3, 3] == 1
    assert encoded[0].sum() == 13
    assert one_hot(np.stack([board, board])).shape == (2, 16, 4, 4)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, test in tests:
        test()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
