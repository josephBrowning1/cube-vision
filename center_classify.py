"""
center_classify.py - classify stickers using each scan's own center stickers
as color references.

A "scan" is one cube under one lighting: all photos with the same
(scramble, lighting). Every face's center is a different color, so the
centers in a scan show what each color looks like under that scan's light.

Steps for each test scan:
  1. Work out which color each center is WITHOUT reading the labels:
     try every one-to-one matching of centers to colors and keep the one
     closest to the global (training) references.
  2. Measure the lighting shift: how far, on average, this scan's centers sit
     from the global references of their matched colors.
  3. Build this scan's references: every global reference moved by that shift,
     and replaced by the actual center wherever that color's center was seen.
  4. Classify every sticker in the scan by nearest reference.

Usage:  python center_classify.py
"""
from itertools import permutations
import numpy as np

from classify import (
    COLORS,
    TRAIN_SCRAMBLES,
    TEST_SCRAMBLES,
    TEST_LIGHTING,
    load_stickers,
    split_by_scramble,
    split_by_lighting,
    compute_references,
    classify,
    print_confusion,
)


def group_scans(stickers):
    scans = {}
    for sticker in stickers:
        key = (sticker["scramble"], sticker["lighting"])
        if key not in scans:
            scans[key] = []
        scans[key].append(sticker)
    return scans


def find_centers(scan):
    centers = []
    for sticker in scan:
        if sticker["position"] == 4:
            centers.append(sticker)
    return centers


def match_centers(centers, references):
    best_colors = None
    best_total = None
    for colors in permutations(COLORS, len(centers)):
        total = 0
        for i in range(len(centers)):
            total = total + np.linalg.norm(centers[i]["lab"] - references[colors[i]])
        if best_total is None or total < best_total:
            best_colors = colors
            best_total = total
    return best_colors


def scan_references(centers, matched_colors, references):
    shifts = []
    for i in range(len(centers)):
        shifts.append(centers[i]["lab"] - references[matched_colors[i]])
    shift = np.median(np.array(shifts), axis=0)

    scan_refs = {}
    for color in references:
        scan_refs[color] = references[color] + shift
    for i in range(len(centers)):
        scan_refs[matched_colors[i]] = centers[i]["lab"]
    return scan_refs


if __name__ == "__main__":
    stickers = load_stickers()
    train = split_by_scramble(stickers, TRAIN_SCRAMBLES)
    test = split_by_scramble(stickers, TEST_SCRAMBLES)
    test = split_by_lighting(test, TEST_LIGHTING)
    references = compute_references(train)

    correct = 0
    total = 0
    confusion = {}
    mistakes = []

    scans = group_scans(test)
    for key in sorted(scans):
        scan = scans[key]
        centers = find_centers(scan)
        matched = match_centers(centers, references)
        refs = scan_references(centers, matched, references)

        print(f"scan scramble {key[0]} / {key[1]}: {len(centers)} centers found")
        for i in range(len(centers)):
            true_color = centers[i]["label"]
            status = "ok" if matched[i] == true_color else "WRONG"
            print(f"  center {centers[i]['filename']}: matched {matched[i]}, true {true_color}  {status}")

        for sticker in scan:
            predicted = classify(sticker["lab"], refs)
            pair = (sticker["label"], predicted)
            confusion[pair] = confusion.get(pair, 0) + 1
            total = total + 1
            if predicted == sticker["label"]:
                correct = correct + 1
            else:
                mistakes.append((sticker, predicted))

    print(f"\ntrain: {len(train)} stickers (scrambles {TRAIN_SCRAMBLES})")
    print(f"test:  {len(test)} stickers (scrambles {TEST_SCRAMBLES}, lighting {TEST_LIGHTING})")
    print(f"accuracy: {correct}/{total} = {100 * correct / total:.1f}%")
    print_confusion(confusion)

    print("\nmistakes:")
    for sticker, predicted in mistakes:
        L, a, b = sticker["lab"]
        print(
            f"  {sticker['filename']} pos {sticker['position']}: "
            f"true {sticker['label']}, predicted {predicted}  "
            f"(L={L:.0f} a={a:.0f} b={b:.0f})"
        )