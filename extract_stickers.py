"""
extract_stickers.py - sample each detected sticker's color and save one row
per sticker, joined with its true label.

Usage:   python extract_stickers.py
Output:  stickers.csv
"""
import os
import csv
import cv2

from check_labels import load_images, RAW_DIR
from find_grid import load_photo, detect_stickers, sticker_color

OUTPUT_FILE = "stickers.csv"


if __name__ == "__main__":
    images = load_images()
    rows = []
    unreadable = []
    backlit = []
    not_nine = []

    for img in images:
        path = os.path.join(RAW_DIR, img.filename)
        photo = load_photo(path)
        if photo is None:
            unreadable.append(img.filename)
            continue

        if img.lighting == "backlit": #skipped because backlit photos are a stress-test, and produce garbage values not suitable for training
            backlit.append(img.filename)
            continue

        stickers = detect_stickers(photo)
        if len(stickers) != 9:
            not_nine.append(img.filename)
            continue

        lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
        for position in range(9):
            L, a, b = sticker_color(lab, stickers[position])
            rows.append([
                img.filename,
                img.scramble,
                img.lighting,
                position,
                img.colors[position],
                round(float(L), 1),
                round(float(a), 1),
                round(float(b), 1),
            ])

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "scramble", "lighting", "position", "label", "L", "a", "b"])
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} sticker rows to {OUTPUT_FILE}")
    if not_nine:
        print(f"Skipped {len(not_nine)} photos (detection didn't find 9): {not_nine}")
    if backlit:
        print(f"Skipped {len(backlit)} backlit photos (stress test, not used): {backlit}")
    if unreadable:
        print(f"Skipped {len(unreadable)} photos (couldn't read the file): {unreadable}")