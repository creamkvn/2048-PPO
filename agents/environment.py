import sys
from pathlib import Path

GAME_DIR = Path(__file__).resolve().parents[1] / "2048"
if str(GAME_DIR) not in sys.path:
    sys.path.insert(0, str(GAME_DIR))

from game2048 import Game2048, Vec2048, move_boards, one_hot  # noqa: E402
