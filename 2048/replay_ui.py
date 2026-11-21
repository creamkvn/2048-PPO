import tkinter as tk
from tkinter import messagebox, ttk
from time import perf_counter

import numpy as np
import torch

from constants import ACTION_NAMES
from game import Game2048
from observations import one_hot
from ui import GameUI
from agents.model import select_model_action


class ReplayUI(GameUI):
    MOVE_SECONDS = 0.5  # 1x targets two moves per second.
    SPEEDS = (1, 2, 5, 10, 100, 1000)
    FAST_SPEED = 100     # From here, several moves share one drawn frame.
    FRAME_SECONDS = 0.03  # Longest time spent moving before the window redraws.

    def __init__(self, model, config, checkpoint_name, seed=10000, speed=1,
                 animations=True, paused=False, root=None, policy=None):
        # policy(board, legal_mask, rng) -> action replaces the model when given.
        if speed not in self.SPEEDS or seed < 0:
            raise ValueError(f"Choose a speed from {self.SPEEDS} and a nonnegative seed")
        if (model is None) == (policy is None):
            raise ValueError("Choose exactly one model or policy")
        self.policy = policy
        self.model = model
        self.device = model.device if model is not None else None
        self.rng = np.random.default_rng(seed)
        self.mask_actions = config.get("mask_actions", True)
        self.playing = not paused
        self.moves = self.invalid_actions = 0
        self.last_action = None
        self._move_id = None
        self._move_started = 0.0
        self._debt = 0.0  # Fractional moves owed to the fast-forward target.
        self._batching = False
        game = Game2048(invalid_move="error" if self.mask_actions else "penalty",
                        invalid_penalty=config.get("invalid_penalty", 1.0),
                        max_invalid_streak=config.get("max_invalid_streak", 10))
        super().__init__(seed=seed, game=game, root=root)
        self.root.title("2048 - Model viewer")
        self.animation_speed = speed
        self.animations_enabled = animations
        self.restart_button.configure(text="Restart seed (R)")

        mode = "Legal moves masked" if self.mask_actions else "Unmasked / invalid-move penalties"
        tk.Label(self.root, text=f"{checkpoint_name}\n{mode}", bg="#faf8ef", wraplength=420).pack()
        controls = tk.Frame(self.root, bg="#faf8ef")
        controls.pack(padx=12, pady=8)
        self.play_button = tk.Button(controls, command=self.toggle_play, width=9)
        self.play_button.grid(row=0, column=0, padx=4)
        self.step_button = tk.Button(controls, text="Step", command=self.step_once, width=7)
        self.step_button.grid(row=0, column=1, padx=4)
        self.speed_var = tk.StringVar(self.root, value=f"{speed}x")
        self.speed_menu = ttk.Combobox(controls, textvariable=self.speed_var,
                                      values=[f"{value}x" for value in self.SPEEDS], state="readonly", width=5)
        self.speed_menu.grid(row=0, column=2, padx=4)
        self.speed_menu.bind("<<ComboboxSelected>>", self.change_speed)
        self.animations_var = tk.BooleanVar(self.root, value=animations)
        tk.Checkbutton(controls, text="Animations", variable=self.animations_var,
                       command=self.change_animations, bg="#faf8ef").grid(row=0, column=3)
        tk.Label(controls, text="Game seed:", bg="#faf8ef").grid(row=1, column=0, pady=8)
        self.seed_var = tk.StringVar(self.root, value=str(seed))
        self.seed_entry = tk.Entry(controls, textvariable=self.seed_var, width=12)
        self.seed_entry.grid(row=1, column=1, columnspan=2)
        tk.Button(controls, text="Restart seed", command=self.restart).grid(row=1, column=3)
        self.details_label = tk.Label(self.root, bg="#faf8ef")
        self.details_label.pack(pady=(0, 8))
        tk.Label(self.root, text="Space: pause/resume   N: step   R: restart seed\n1x = 2 moves/sec; timing depends on rendering and inference.\n100x and 1000x skip animations and draw only some moves.",
                 bg="#faf8ef", fg="#666666").pack(pady=(0, 12))
        self.draw()
        self._schedule_move(immediate=True)

    def _cancel_move(self):
        if self._move_id is not None:
            self.root.after_cancel(self._move_id)
            self._move_id = None

    def _schedule_move(self, immediate=False):
        self._cancel_move()
        if self.playing and not self.done and not self.animating:
            interval = self.FRAME_SECONDS if self.animation_speed >= self.FAST_SPEED else self.MOVE_SECONDS / self.animation_speed
            remaining = interval - (perf_counter() - self._move_started)
            delay = 0 if immediate else max(1, round(remaining * 1000))
            self._move_id = self.root.after(delay, self._tick)

    def _tick(self):
        self._move_id = None
        if not self.playing:
            return
        if self.animation_speed >= self.FAST_SPEED:
            self._fast_forward()
        else:
            self._advance()

    def _fast_forward(self):
        """Play the moves due since the last frame, then draw once.

        Windows timers and drawing are too slow for one frame per move. The time
        limit keeps buttons responsive when the agent cannot reach the target.
        """
        if self.done or self.animating:
            return
        started = perf_counter()
        elapsed = min(started - self._move_started, 3 * self.FRAME_SECONDS)
        self._debt = min(self._debt, 1.0) + elapsed * self.animation_speed / self.MOVE_SECONDS
        self._batching = True
        try:
            while not self.done and self._debt >= 1:
                self._advance()
                self._debt -= 1
                if perf_counter() - started >= self.FRAME_SECONDS:
                    break
        finally:
            self._batching = False
        self._move_started = started
        self.draw()
        self.on_move_finished()

    @torch.inference_mode()
    def _advance(self):
        if self.done or self.animating:
            return
        # Plan:
        # Match deterministic evaluation, including the checkpoint's mask setting.
        # Let the display finish before scheduling another environment step.
        legal = self.game.legal_mask()
        if self.policy is not None:
            self.last_action = self.policy(self.game.board, legal, self.rng)
        else:
            self.last_action = select_model_action(self.model, self.game.board,
                                                   legal if self.mask_actions else None)
        self.moves += 1
        self.invalid_actions += int(not legal[self.last_action])
        self._move_started = perf_counter()
        self.play_action(self.last_action)
        if not self._batching:
            self._refresh_controls()

    def play_action(self, action):
        if not self._batching:
            super().play_action(action)
            return
        _, _, terminated, self.truncated, self.last_info = self.game.step(action)
        self.done = terminated or self.truncated

    def on_move_finished(self):
        if self.done:
            self.playing = False
        self._refresh_controls()
        self._schedule_move()

    def toggle_play(self):
        if self.done:
            return
        self.playing = not self.playing
        self._schedule_move(immediate=True)
        if self.animating:
            self.status_label.configure(text="Playing" if self.playing else "Paused")
            self._refresh_controls()
        else:
            self.draw()

    def step_once(self):
        self.playing = False
        self._cancel_move()
        self._advance()

    def change_speed(self, event=None):
        self.animation_speed = int(self.speed_var.get().removesuffix("x"))
        self._schedule_move()

    def change_animations(self):
        self.animations_enabled = self.animations_var.get()
        if not self.animations_enabled and self.animating:
            self._cancel_animation()
            self._finish_move()

    def restart(self):
        try:
            seed = int(self.seed_var.get())
            if seed < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid seed", "Enter a nonnegative whole number, then restart.", parent=self.root)
            return
        self._cancel_move()
        self._cancel_animation()
        self.game.reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.done = self.truncated = False
        self.last_info = self.last_action = None
        self.moves = self.invalid_actions = 0
        self.draw()
        self._schedule_move(immediate=True)

    def on_key(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Combobox)):
            return
        key = event.keysym.lower()
        if key == "space":
            self.toggle_play()
            return "break"
        if key == "n":
            self.step_once()
        elif key == "r":
            self.restart()

    def _refresh_controls(self):
        if not hasattr(self, "play_button"):
            return
        self.play_button.configure(text="Pause" if self.playing else "Play", state="disabled" if self.done else "normal")
        self.step_button.configure(state="disabled" if self.done or self.animating else "normal")

    def draw(self):
        super().draw()
        if not hasattr(self, "details_label"):
            return
        self.score_label.configure(text=f"Score: {self.game.score}    Max tile: {self.game.max_tile}")
        if self.done:
            status = "Stopped: invalid-move limit reached." if self.truncated else "Game over. Restart the seed to replay."
        else:
            status = "Playing" if self.playing else "Paused"
            if self.game.won:
                status += " - 2048 reached!"
        self.status_label.configure(text=status)
        action = ACTION_NAMES[self.last_action] if self.last_action is not None else "-"
        self.details_label.configure(text=f"Moves: {self.moves}    Last action: {action}    Invalid: {self.invalid_actions}")
        self._refresh_controls()

    def close(self):
        self.playing = False
        self._cancel_move()
        super().close()
