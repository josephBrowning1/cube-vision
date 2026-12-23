"""
evaluate_detection.py - run grid detection on every labeled photo and report
how often it finds exactly 9 stickers, per lighting condition.

Usage:  python evaluate_detection.py
"""
import os
from collections import defaultdict

from check_labels import load_images, RAW_DIR
from find_grid import load_photo, detect_stickers


def group_by_lighting(images):
    groups = defaultdict(list)
    for img in images:
        groups[img.lighting].append(img)
    return groups


def evaluate_group(images):
    found = 0
    failures = []
    for img in images:
        path = os.path.join(RAW_DIR, img.filename)
        photo = load_photo(path)
        if photo is None:
            failures.append(f"{img.filename} (couldn't read)")
            continue

        stickers = detect_stickers(photo)
        if len(stickers) == 9:
            found = found + 1
        else:
            failures.append(f"{img.filename} ({len(stickers)} stickers)")
    return found, failures


images = load_images()
groups = group_by_lighting(images)

total_found = 0
for lighting in sorted(groups):
    group = groups[lighting]
    found, failures = evaluate_group(group)
    total_found = total_found + found
    print(f"{lighting}: {found}/{len(group)} found 9 stickers")
    for failure in failures:
        print(f"    failed: {failure}")

print(f"\nOverall: {total_found}/{len(images)}")