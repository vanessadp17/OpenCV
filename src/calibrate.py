import sys
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from settings import Settings


def save_calibration(calib: tuple) -> None:
    mtx, dist, rvecs, tvecs = calib
    path = Settings.calib_dir / Settings.calib_data
    np.savez(
        path,
        camMatrix=mtx,
        distCoef=dist,
        rVector=rvecs,
        tVector=tvecs,
    )

def load_calibration():
    path = Settings.calib_dir / f"{Settings.calib_data}.npz"
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Run 3.1 camera_calibration/calibration_script.py first."
        )
    calib_data = np.load(path)
    print(calib_data.files)

    cam_mat = calib_data["camMatrix"]
    dist_coef = calib_data["distCoef"]
    r_vectors = calib_data["rVector"]
    t_vectors = calib_data["tVector"]
    
    return cam_mat, dist_coef, r_vectors, t_vectors