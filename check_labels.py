"""
check_labels.py - sanity-check labels.csv before using it for training.

Usage:  python check_labels.py
"""
import os
from collections import Counter, defaultdict

LABELS_FILE = "labels.csv"
RAW_DIR = os.path.join("data", "raw")
VALID_COLORS = "WYROGB"
VALID_LIGHTING = ["warm", "overhead", "dim", "daylight", "backlit", "flash"]


class Image:
    def __init__(self, filename, scramble, lighting, colors):
        self.filename = filename
        self.scramble = scramble
        self.lighting = lighting
        self.colors = colors


def load_images():
    images = []
    with open(LABELS_FILE) as f:
        next(f)  # skip the header line
        for line in f:
            line = line.strip()
            if not line:
                continue
            filename, scramble, lighting, colors = line.split(",")
            images.append(Image(filename, scramble, lighting, colors))
    return images


def check_image(img):
    problems = []

    if len(img.colors) != 9:
        problems.append(f"{img.filename}: {len(img.colors)} colors, expected 9")

    bad_letters = []
    for letter in img.colors:
        if letter not in VALID_COLORS and letter not in bad_letters:
            bad_letters.append(letter)
    if bad_letters:
        problems.append(f"{img.filename}: invalid letters {bad_letters}")

    path = os.path.join(RAW_DIR, img.filename)
    if not os.path.exists(path):
        problems.append(f"{img.filename}: photo not found in {RAW_DIR}")

    if img.lighting not in VALID_LIGHTING:
        problems.append(f"{img.filename}: unknown lighting '{img.lighting}'")

    if not img.scramble.isdigit():
        problems.append(f"{img.filename}: scramble '{img.scramble}' is not a number")

    return problems


def rotate90(colors):
    rotated = [""] * 9
    for r in range(3):
        for c in range(3):
            new_r = c
            new_c = 2 - r
            rotated[new_r * 3 + new_c] = colors[r * 3 + c]
    return "".join(rotated)


def all_rotations(colors):
    rotations = [colors]
    for i in range(3):
        last = rotations[len(rotations) - 1]
        rotations.append(rotate90(last))
    return rotations


def group_images(images):
    groups = defaultdict(list)
    for img in images:
        key = (img.scramble, img.lighting)
        groups[key].append(img)
    return groups


def check_group(group):
    if len(group) != 6:
        return [f"incomplete ({len(group)}/6 faces), skipped count and center checks"]

    problems = []

    all_colors = ""
    for img in group:
        all_colors = all_colors + img.colors

    counts = Counter(all_colors)
    for color in VALID_COLORS:
        if counts[color] != 9:
            problems.append(f"{color} appears {counts[color]} times, expected 9")

    centers = []
    for img in group:
        centers.append(img.colors[4])
    if len(set(centers)) != 6:
        problems.append(f"duplicate centers: {centers}")

    return problems


def check_rotations(images):
    problems = []
    faces = defaultdict(list)
    for img in images:
        key = (img.scramble, img.colors[4])
        faces[key].append(img)

    for key in faces:
        scramble = key[0]
        center = key[1]
        same_face = faces[key]
        reference = same_face[0]
        for other in same_face[1:]:
            if other.colors not in all_rotations(reference.colors):
                problems.append(
                    f"scramble {scramble}, center {center}: "
                    f"{reference.filename} and {other.filename} "
                    f"don't match under any rotation"
                )
    return problems


if __name__ == "__main__":
    images = load_images()

    good_images = []
    for img in images:
        problems = check_image(img)
        if problems:
            for problem in problems:
                print(f"[image] {problem}")
        else:
            good_images.append(img)

    groups = group_images(good_images)
    for key in sorted(groups):
        scramble = key[0]
        lighting = key[1]
        problems = check_group(groups[key])
        if problems:
            for problem in problems:
                print(f"[group] scramble {scramble} / {lighting}: {problem}")
        else:
            print(f"[group] scramble {scramble} / {lighting}: OK")

    for problem in check_rotations(good_images):
        print(f"[rotation] {problem}")

    skipped = len(images) - len(good_images)
    print(f"\nChecked {len(images)} images, {skipped} skipped due to image errors.")