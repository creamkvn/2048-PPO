import tkinter as tk
from time import perf_counter

from board import move_boards
from constants import DOWN, LEFT, MAX_EXPONENT, RIGHT, SIZE, UP
from game import Game2048
from observations import tile_values


class GameUI:
    """Display one game without coupling the environment to Tkinter."""

    CELL_SIZE = 96
    GAP = 10
    SLIDE_SECONDS = 0.14
    POP_SECONDS = 0.12

    TILE_COLORS = {
        0: "#cdc1b4", 2: "#eee4da", 4: "#ede0c8", 8: "#f2b179",
        16: "#f59563", 32: "#f67c5f", 64: "#f65e3b", 128: "#edcf72",
        256: "#edcc61", 512: "#edc850", 1024: "#edc53f", 2048: "#edc22e",
    }
    KEY_ACTIONS = {
        "Left": LEFT, "Right": RIGHT, "Up": UP, "Down": DOWN,
        "a": LEFT, "d": RIGHT, "w": UP, "s": DOWN,
    }

    def __init__(self, seed=None, game=None, root=None):
        self.game = game if game is not None else Game2048()
        self.game.reset(seed=seed)
        self.done = False
        self.animating = False
        self.animations_enabled = True
        self.animation_speed = 1
        self.last_info = None
        self.truncated = False
        self._after_id = None
        self.root = root if root is not None else tk.Tk()
        self.root.title("2048")
        self.root.configure(bg="#faf8ef")
        self.root.resizable(False, False)

        tk.Label(self.root, text="2048", font=("Arial", 32, "bold"),
                 bg="#faf8ef", fg="#776e65").pack(pady=(16, 4))
        self.score_label = tk.Label(self.root, font=("Arial", 14), bg="#faf8ef")
        self.score_label.pack()
        width = SIZE * (self.CELL_SIZE + self.GAP) + self.GAP
        self.canvas = tk.Canvas(self.root, width=width, height=width,
                                bg="#bbada0", highlightthickness=0)
        self.canvas.pack(padx=20, pady=12)
        for row in range(SIZE):
            for column in range(SIZE):
                x, y = self._position(row, column)
                self.canvas.create_rectangle(x, y, x + self.CELL_SIZE,
                                             y + self.CELL_SIZE,
                                             fill=self.TILE_COLORS[0], outline="")

        self.status_label = tk.Label(self.root, bg="#faf8ef", font=("Arial", 11))
        self.status_label.pack(pady=4)
        self.restart_button = tk.Button(self.root, text="New game (R)", command=self.restart)
        self.restart_button.pack(pady=(4, 16))
        self.root.bind("<KeyPress>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()

    def on_key(self, event):
        key = event.keysym
        if key.lower() == "r":
            self.restart()
            return
        action = self.KEY_ACTIONS.get(key, self.KEY_ACTIONS.get(key.lower()))
        if self.animating or self.done or action is None or not self.game.legal_mask()[action]:
            return
        self.play_action(action)

    def play_action(self, action):
        """Apply one move, then display it with or without animation."""
        if self.animating or self.done:
            return
        before = self.game.board
        moved, _, _ = move_boards(before[None], action)
        _, _, terminated, truncated, self.last_info = self.game.step(action)
        self.truncated = truncated
        self.done = terminated or truncated
        if not self.animations_enabled or not self.last_info["valid"]:
            self._finish_move()
            return
        movements, merges = self._movements(before, action)
        after = self.game.board
        spawned = set(zip(*(after != moved[0]).nonzero()))
        self._slide_seconds = self.SLIDE_SECONDS / self.animation_speed
        self._pop_seconds = self.POP_SECONDS / self.animation_speed
        self.animating = True
        self._animate_slide(movements, merges, spawned, after, perf_counter())

    def restart(self):
        self._cancel_animation()
        self.game.reset()
        self.done = False
        self.truncated = False
        self.last_info = None
        self.draw()

    def _position(self, row, column):
        return (self.GAP + column * (self.CELL_SIZE + self.GAP),
                self.GAP + row * (self.CELL_SIZE + self.GAP))

    def _tile(self, row, column, value, scale=1.0):
        x, y = self._position(row, column)
        inset = self.CELL_SIZE * (1 - scale) / 2
        self.canvas.create_rectangle(
            x + inset, y + inset, x + self.CELL_SIZE - inset,
            y + self.CELL_SIZE - inset, fill=self.TILE_COLORS.get(value, "#3c3a32"),
            outline="", tags="tile",
        )
        self.canvas.create_text(
            x + self.CELL_SIZE / 2, y + self.CELL_SIZE / 2, text=str(value),
            font=("Arial", max(1, int((22 if value < 10000 else 18) * scale)), "bold"),
            fill="#776e65" if value <= 4 else "#f9f6f2", tags="tile",
        )

    @staticmethod
    def _movements(board, action):
        """Track each original tile to its destination for display."""
        movements, merges = [], set()
        for line in range(SIZE):
            cells = [(line, i) if action in (LEFT, RIGHT) else (i, line)
                     for i in range(SIZE)]
            if action in (RIGHT, DOWN):
                cells.reverse()
            occupied = [cell for cell in cells if board[cell] != 0]
            source, target = 0, 0
            while source < len(occupied):
                start = occupied[source]
                exponent = int(board[start])
                destination = cells[target]
                movements.append((start, destination, 1 << exponent))
                if (source + 1 < len(occupied)
                        and board[occupied[source + 1]] == exponent
                        and exponent < MAX_EXPONENT):
                    source += 1
                    movements.append((occupied[source], destination, 1 << exponent))
                    merges.add(destination)
                source += 1
                target += 1
        return movements, merges

    def _animate_slide(self, movements, merges, spawned, after, started):
        progress = min((perf_counter() - started) / self._slide_seconds, 1.0)
        eased = 1 - (1 - progress) ** 3
        self.canvas.delete("tile")
        for (row, column), (end_row, end_column), value in movements:
            self._tile(row + (end_row - row) * eased,
                       column + (end_column - column) * eased, value)
        if progress < 1:
            self._after_id = self.root.after(
                16, lambda: self._animate_slide(movements, merges, spawned, after, started))
        else:
            self._animate_pop(after, merges, spawned, perf_counter())

    def _animate_pop(self, board, merges, spawned, started):
        progress = min((perf_counter() - started) / self._pop_seconds, 1.0)
        self.canvas.delete("tile")
        for row, values in enumerate(tile_values(board)):
            for column, value in enumerate(values):
                if not value:
                    continue
                cell = (row, column)
                scale = 1.0
                if cell in spawned:
                    scale = 0.3 + 0.7 * progress
                elif cell in merges:
                    scale = 1 + 0.12 * (1 - abs(2 * progress - 1))
                self._tile(row, column, int(value), scale)
        if progress < 1:
            self._after_id = self.root.after(
                16, lambda: self._animate_pop(board, merges, spawned, started))
        else:
            self._finish_move()

    def _finish_move(self):
        self._after_id = None
        self.animating = False
        self.draw()
        self.on_move_finished()

    def on_move_finished(self):
        """Hook for the model viewer to schedule its next move."""

    def _cancel_animation(self):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.animating = False

    def close(self):
        self._cancel_animation()
        self.root.destroy()

    def draw(self):
        self.canvas.delete("tile")
        for row, values in enumerate(tile_values(self.game.board)):
            for column, value in enumerate(values):
                if value:
                    self._tile(row, column, int(value))
        self.score_label.configure(text=f"Score: {self.game.score}")
        if self.done:
            status = "Game over. Press R to play again."
        elif self.game.won:
            status = "2048 reached! Keep playing or press R."
        else:
            status = "Arrow keys or WASD to move."
        self.status_label.configure(text=status)

    def run(self):
        self.root.mainloop()
