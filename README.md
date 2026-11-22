## Setup

Open PowerShell in the project folder, where `requirements.txt` and `replay.py` are located. Use Python 3.14 with Tkinter.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Play 2048

```powershell
.\.venv\Scripts\python.exe 2048/game2048.py --ui
```

Use the arrow keys to move the tiles.

## Watch the trained AI

```powershell
.\.venv\Scripts\python.exe replay.py --checkpoint runs/study/shaped_seed0/best.zip
```

The replay uses the included model on CPU. If the checkpoint is missing, you can still use the search agent.

```powershell
.\.venv\Scripts\python.exe replay.py --search
```
