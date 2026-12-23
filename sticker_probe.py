"""
sticker_probe.py - click on stickers in a cube photo to see their color values.

Usage:  python sticker_probe.py data/raw/IMG_8301.jpeg
Click a sticker -> prints average LAB, LAB hue angle, and chroma of a small
patch around the click.
Press q to quit.
"""
import sys
import cv2
import numpy as np

PATCH = 7  # half-width of the patch to average (15x15 px)

path = sys.argv[1]
img = cv2.imread(path)
if img is None:
    sys.exit(f"Couldn't read {path}")

# Resize photo so the window fits on screen.
scale = 800 / max(img.shape[:2])
img = cv2.resize(img, None, fx=scale, fy=scale)

lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)


def patch_mean(arr, x, y):
    region = arr[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1]
    pixels = region.reshape(-1, 3)
    return pixels.mean(axis=0)


def on_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    L, a, b = patch_mean(lab, x, y)

    # OpenCV stores a and b with 128 as neutral gray; shift so 0 is neutral.
    a_c = a - 128
    b_c = b - 128

    hue = np.degrees(np.arctan2(b_c, a_c))
    chroma = np.hypot(a_c, b_c)

    print(f"({x},{y})  L={L:.1f}  a={a:.1f}  b={b:.1f}  "
          f"hue={hue:.1f}  chroma={chroma:.1f}")

    cv2.rectangle(img, (x - PATCH, y - PATCH), (x + PATCH, y + PATCH), (0, 0, 0), 1)
    cv2.imshow("probe", img)


cv2.imshow("probe", img)
cv2.setMouseCallback("probe", on_click)
while cv2.waitKey(20) & 0xFF != ord("q"):
    pass
cv2.destroyAllWindows()