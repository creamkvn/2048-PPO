import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agents.model import build_model
from agents.environment import TrainingEnv
from train import Config
from evaluate import evaluate
from replay_ui import ReplayUI
from ui import GameUI


@pytest.fixture
def viewer():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display unavailable: {error}")
    root.withdraw()
    model = build_model(Config(channels=8, hidden_size=16), TrainingEnv(Config(num_envs=1)))
    ui = ReplayUI(model, {"mask_actions": True}, "test.pt", seed=10000,
                  paused=True, animations=False, root=root)
    yield ui
    if root.winfo_exists():
        ui.close()


def finish_animation(ui):
    deadline = time.monotonic() + 2
    while ui.animating and time.monotonic() < deadline:
        ui.root.update()
        time.sleep(0.003)
    assert not ui.animating


def test_replay_matches_evaluation_and_restarts_same_seed(viewer):
    initial = viewer.game.board
    expected = evaluate([10000], model=viewer.model)[0]
    while not viewer.done and viewer.moves < 10000:
        viewer.step_once()
    assert viewer.done and not viewer.playing and viewer._move_id is None
    assert viewer.moves == expected["length"]
    assert viewer.game.score == expected["score"]
    assert viewer.game.max_tile == expected["max_tile"]
    assert viewer.invalid_actions == expected["invalid_actions"] == 0
    viewer.restart()
    np.testing.assert_array_equal(viewer.game.board, initial)
    viewer.step_once()
    first_action, first_board = viewer.last_action, viewer.game.board
    viewer.restart()
    viewer.step_once()
    assert viewer.last_action == first_action
    np.testing.assert_array_equal(viewer.game.board, first_board)


def test_pause_step_and_timer_cancellation(viewer):
    viewer.toggle_play()
    assert viewer.playing and viewer._move_id is not None
    viewer.toggle_play()
    assert not viewer.playing and viewer._move_id is None
    viewer.root.update()
    assert viewer.moves == 0
    viewer.step_once()
    assert viewer.moves == 1 and not viewer.playing and viewer._move_id is None
    viewer.toggle_play()
    old_timer = viewer._move_id
    viewer.restart()
    assert viewer.moves == 0 and viewer.playing and viewer._move_id != old_timer
    assert old_timer not in viewer.root.tk.call("after", "info")
    viewer.toggle_play()


def test_speed_controls_set_move_interval(viewer, monkeypatch):
    monkeypatch.setattr("replay_ui.perf_counter", lambda: 10.0)
    original_after = viewer.root.after
    delays = []

    def after(delay, callback):
        delays.append(delay)
        return original_after(delay, callback)

    monkeypatch.setattr(viewer.root, "after", after)
    viewer.playing = True
    viewer._move_started = 10.0
    for speed, delay in ((1, 500), (2, 250), (5, 100), (10, 50), (100, 30), (1000, 30)):
        viewer.speed_var.set(f"{speed}x")
        viewer.change_speed()
        assert delays[-1] == delay and viewer.animation_speed == speed
    viewer.toggle_play()


@pytest.mark.parametrize("speed", [100, 1000])
def test_fast_speeds_match_evaluation_and_draw_fewer_frames(viewer, monkeypatch, speed):
    expected = evaluate([10000], model=viewer.model)[0]
    frames = []
    draw = viewer.draw
    monkeypatch.setattr(viewer, "draw", lambda: (frames.append(viewer.moves), draw()))
    viewer.animations_var.set(True)
    viewer.change_animations()
    viewer.speed_var.set(f"{speed}x")
    viewer.change_speed()
    viewer.toggle_play()
    deadline = time.monotonic() + 30
    while not viewer.done and time.monotonic() < deadline:
        viewer.root.update()
        time.sleep(0.001)
    assert viewer.done and not viewer.playing and viewer._move_id is None
    assert (viewer.moves, viewer.game.score) == (expected["length"], expected["score"])
    assert len(frames) < viewer.moves
    assert viewer.play_button["state"] == "disabled" and "Game over" in viewer.status_label["text"]


def test_fast_speed_pauses_and_steps_one_move(viewer):
    viewer.speed_var.set("1000x")
    viewer.change_speed()
    viewer.toggle_play()
    deadline = time.monotonic() + 10
    while viewer.moves == 0 and time.monotonic() < deadline:
        viewer.root.update()
    viewer.toggle_play()
    paused_at = viewer.moves
    viewer.root.update()
    assert 0 < paused_at == viewer.moves and viewer._move_id is None
    if not viewer.done:
        viewer.step_once()
        assert viewer.moves == paused_at + 1


def test_animation_toggle_and_restart_cancel_inflight_frames(viewer):
    viewer.animations_var.set(True)
    viewer.change_animations()
    viewer.step_once()
    assert viewer.animating and viewer._after_id is not None
    board = viewer.game.board
    viewer.animations_var.set(False)
    viewer.change_animations()
    assert not viewer.animating and viewer._after_id is None
    assert viewer.moves == 1 and viewer._move_id is None
    np.testing.assert_array_equal(viewer.game.board, board)
    viewer.animations_var.set(True)
    viewer.change_animations()
    viewer.step_once()
    viewer.restart()
    assert viewer.moves == 0 and not viewer.animating and viewer._after_id is None
    viewer.root.update()
    assert viewer.moves == 0


def test_animated_single_step_finishes_without_extra_moves(viewer):
    viewer.animations_var.set(True)
    viewer.change_animations()
    viewer.speed_var.set("10x")
    viewer.change_speed()
    viewer.step_once()
    assert viewer._slide_seconds == pytest.approx(GameUI.SLIDE_SECONDS / 10)
    finish_animation(viewer)
    assert viewer.moves == 1 and viewer._move_id is None and viewer._after_id is None
    assert viewer.step_button["state"] == "normal"


def test_penalty_model_stops_at_invalid_streak(viewer):
    viewer.mask_actions = False
    viewer.game._vec.invalid_move = "penalty"
    viewer.game._vec.max_invalid_streak = 2
    board = np.zeros((4, 4), dtype=np.int8)
    board[0, 0] = 1
    viewer.game.set_board(board)
    with torch.no_grad():
        viewer.model.policy.action_net.weight.zero_()
        viewer.model.policy.action_net.bias[:] = torch.tensor([100., -100., -100., -100.])
    viewer.step_once()
    viewer.step_once()
    assert viewer.done and viewer.truncated and viewer.invalid_actions == 2
    assert "invalid-move limit" in viewer.status_label["text"]
    assert viewer.play_button["state"] == "disabled"


def test_invalid_seed_leaves_game_unchanged(viewer, monkeypatch):
    errors = []
    monkeypatch.setattr("replay_ui.messagebox.showerror", lambda *args, **kwargs: errors.append(args))
    initial = viewer.game.board
    viewer.seed_var.set("-1")
    viewer.restart()
    assert errors
    np.testing.assert_array_equal(viewer.game.board, initial)


def test_editing_seed_does_not_trigger_shortcuts(viewer):
    viewer.on_key(SimpleNamespace(widget=viewer.seed_entry, keysym="space"))
    assert not viewer.playing
    viewer.on_key(SimpleNamespace(widget=viewer.canvas, keysym="n"))
    assert viewer.moves == 1


def test_human_game_still_moves_and_restarts(viewer):
    root = tk.Toplevel(viewer.root)
    root.withdraw()
    ui = GameUI(seed=0, root=root)
    ui.animations_enabled = False
    action = int(np.flatnonzero(ui.game.legal_mask())[0])
    key = ("Left", "Right", "Up", "Down")[action]
    ui.on_key(SimpleNamespace(keysym=key))
    assert ui.last_info["valid"]
    ui.restart()
    assert ui.game.score == 0 and np.count_nonzero(ui.game.board) == 2
    ui.close()
