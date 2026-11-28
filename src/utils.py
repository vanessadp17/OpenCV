import os
from pathlib import Path

def check_dir(path: str | Path):
    if not os.path.isdir(path):
        os.makedirs(path)
        print(f'"{path}" Directory is created.')
    else:
        print(f'"{path}" Directory already Exists.')