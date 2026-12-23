"""
find_grid.py - find the 9 stickers of a cube face in a photo.

Usage:  python find_grid.py data/raw/IMG_8306.jpeg
"""
import sys
import cv2
import numpy as np

CHROMA_MIN = 20        # above this: colored sticker
L_MIN = 100            # above this: white sticker
KERNEL_SIZE = 5        # shrink/grow neighborhood for cleaning the mask
ASPECT_MIN = 0.7       # minimum short side / long side for a sticker
FILL_MIN = 0.8         # minimum area / rotated-rectangle area for a sticker
SIZE_TOLERANCE = 0.6   # max fractional difference from the median sticker area
MIN_AREA_FRACTION = 0.002 #fraction of area that gets counted as a blob (eliminates super small specks that are squareish)
PATCH_FRACTION = 0.4   # color patch width as a fraction of the sticker's side length

def sticker_mask(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128
    b = lab[:, :, 2] - 128
    chroma = np.hypot(a, b)

    is_sticker = (chroma > CHROMA_MIN) | (L > L_MIN)
    return is_sticker.astype(np.uint8) * 255


def clean_mask(mask):
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def is_outer_boundary(hierarchy, index):
    parent = hierarchy[0][index][3]
    return parent == -1

def get_min_area(mask):
    height = mask.shape[0]
    width = mask.shape[1]
    return height * width * MIN_AREA_FRACTION

def touches_border(contour, mask):
    x, y, w, h = cv2.boundingRect(contour)
    height = mask.shape[0]
    width = mask.shape[1]
    if x <= 0 or y <= 0:
        return True
    if x + w >= width or y + h >= height:
        return True
    return False

def find_regions(mask):
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    regions = []
    if hierarchy is None:
        return regions

    min_area = get_min_area(mask)

    for index in range(len(contours)):
        if not is_outer_boundary(hierarchy, index):
            continue

        contour = contours[index]
        area = cv2.contourArea(contour)
        rect = cv2.minAreaRect(contour)
        center = rect[0]
        w = rect[1][0]
        h = rect[1][1]
        if area == 0 or w == 0 or h == 0:
            continue
        if area < min_area:
            continue
        if touches_border(contour, mask):
            continue
        aspect = min(w, h) / max(w, h)
        fill = area / (w * h)

        regions.append({
            "contour": contour,
            "center": center,
            "area": area,
            "aspect": aspect,
            "fill": fill,
        })
    return regions


def get_area(region):
    return region["area"]


def filter_stickers(regions):
    candidates = []
    for region in regions:
        if region["aspect"] > ASPECT_MIN and region["fill"] > FILL_MIN:
            candidates.append(region)

    if len(candidates) == 0:
        return []

    by_area = sorted(candidates, key=get_area)
    median_area = by_area[len(by_area) // 2]["area"]

    stickers = []
    for region in candidates:
        difference = abs(region["area"] - median_area) / median_area
        if difference <= SIZE_TOLERANCE:
            stickers.append(region)
    return stickers


def get_x(sticker):
    return sticker["center"][0]


def get_y(sticker):
    return sticker["center"][1]


def sort_grid(stickers):
    by_y = sorted(stickers, key=get_y)

    ordered = []
    for row_start in range(0, 9, 3):
        row = by_y[row_start:row_start + 3]
        row = sorted(row, key=get_x)
        for sticker in row:
            ordered.append(sticker)
    return ordered


def load_photo(path):
    img = cv2.imread(path)
    if img is None:
        return None
    scale = 800 / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale)


def detect_stickers(img):
    mask = sticker_mask(img)
    mask = clean_mask(mask)
    regions = find_regions(mask)
    stickers = filter_stickers(regions)
    if len(stickers) == 9:
        stickers = sort_grid(stickers)
    return stickers


def sticker_color(lab, sticker):
    side = np.sqrt(sticker["area"])
    half = int(side * PATCH_FRACTION / 2)
    cx = int(sticker["center"][0])
    cy = int(sticker["center"][1])
    patch = lab[cy - half:cy + half + 1, cx - half:cx + half + 1]
    pixels = patch.reshape(-1, 3)
    return np.median(pixels, axis=0)


def draw_regions(img, regions):
    out = img.copy()
    for i in range(len(regions)):
        region = regions[i]
        cv2.drawContours(out, [region["contour"]], -1, (255, 0, 255), 2)
        cx = int(region["center"][0])
        cy = int(region["center"][1])
        cv2.putText(
            out,
            str(i),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    img = load_photo(path)
    if img is None:
        sys.exit(f"Couldn't read {path}")

    mask = sticker_mask(img)
    mask = clean_mask(mask)
    regions = find_regions(mask)
    stickers = filter_stickers(regions)

    for i in range(len(regions)):
        region = regions[i]
        print(
            f"{i}: area={region['area']:.0f}  "
            f"aspect={region['aspect']:.2f}  "
            f"fill={region['fill']:.2f}"
        )

    print(f"\n{len(regions)} regions found, {len(stickers)} kept as stickers")
    if len(stickers) != 9:
        print(f"Found {len(stickers)} stickers, expected 9. Please retake the photo.")
    else:
        stickers = sort_grid(stickers)

    cv2.imshow("mask", mask)
    cv2.imshow("all regions", draw_regions(img, regions))
    cv2.imshow("stickers", draw_regions(img, stickers))
    cv2.waitKey(0)
    cv2.destroyAllWindows()