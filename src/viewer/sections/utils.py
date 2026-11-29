import os
from pathlib import Path

def check_dir(path: str):
    path = Path(path)
    if not os.path.isdir(path):
        path.mkdir(parents=True, exist_ok=True)
        print(f'"{path}" Directory is created.')
    else:
        print(f'"{path}" Directory already Exists.')