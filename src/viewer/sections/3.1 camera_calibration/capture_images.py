import sys
from pathlib import Path

import cv2 as cv
import os
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from viewer.sections.settings import Settings as S
from viewer.sections.utils import check_dir

Chess_Board_Dimensions = S.chessboard_dim

# checks images dir is exist or not
image_path = f"{S.images_path}/webcam"
check_dir(image_path)

# continue numbering after the highest existing image<N>.png, never overwrites
existing = [
    int(m.group(1))
    for f in os.listdir(image_path)
    if (m := re.fullmatch(r"image(\d+)\.png", f))
]
n = max(existing) + 1 if existing else 0  # number of the next image to save
saved = 0  # images saved in this run
print(f"{len(existing)} existing images, next is image{n}.png")

criteria = S.termination_criteria


def detect_chessboard(image, grayImage, criteria, boardDimension):
    ret, corners = cv.findChessboardCorners(grayImage, boardDimension)
    if ret == True:
        corners1 = cv.cornerSubPix(grayImage, corners, (3, 3), (-1, -1), criteria)
        image = cv.drawChessboardCorners(image, boardDimension, corners1, ret)

    return image, ret


cap = cv.VideoCapture(0)

while True:
    _, frame = cap.read()
    copyFrame = frame.copy()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    image, board_detected = detect_chessboard(
        frame, gray, criteria, Chess_Board_Dimensions
    )
    # print(ret)
    cv.putText(
        frame,
        f"saved_img : {saved} (total {len(existing) + saved})",
        (30, 40),
        S.font,
        1.4,
        S.green,
        2,
        S.line,
    )

    cv.imshow("frame", frame)
    # copyframe; without augmentation
    cv.imshow("copyFrame", copyFrame)

    key = cv.waitKey(1)

    if key == ord("q"):
        break
    if key == ord("s") and board_detected == True:
        # the checker board image gets stored
        cv.imwrite(f"{image_path}/image{n}.png", copyFrame)

        print(f"saved image{n}.png")
        n += 1  # the image counter: incrementing
        saved += 1
cap.release()
cv.destroyAllWindows()

print(f"Saved {saved} images this run, {len(existing) + saved} in {image_path}/")
