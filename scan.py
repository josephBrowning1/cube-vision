"""
scan.py - read a whole cube from 6 photos and print a solution.

Shooting protocol (follow it exactly):
  start: white on top, green facing the camera
  photo 1: green face
  y   -> photo 2: red face
  y   -> photo 3: blue face
  y   -> photo 4: orange face
  x'  -> photo 5: white face   (red edge at the top of the photo)
  y2  -> photo 6: yellow face  (red edge at the top of the photo)

Usage:
  python scan.py G.jpeg R.jpeg B.jpeg O.jpeg W.jpeg Y.jpeg

Filenames can be full paths or just names inside data\\raw.
"""
import os
import sys
import cv2
import kociemba

from check_labels import RAW_DIR, rotate90
from find_grid import load_photo, detect_stickers, sticker_color
from classify import load_stickers, compute_references, classify
from center_classify import match_centers, scan_references

FACE_ORDER = "GRBOWY"                 # order the photos are taken in
ROTATIONS = [0, 0, 0, 0, 1, 1]        # rotate90s per photo to reach Kociemba orientation
COLOR_TO_FACE = {"W": "U", "R": "R", "G": "F", "Y": "D", "O": "L", "B": "B"}
KOCIEMBA_ORDER = [4, 1, 0, 5, 3, 2]   # which photo fills slot U, R, F, D, L, B


def resolve_path(name):
    if os.path.exists(name):
        return name
    inside_raw = os.path.join(RAW_DIR, name)
    if os.path.exists(inside_raw):
        return inside_raw
    return None


def read_face(name):
    path = resolve_path(name)
    if path is None:
        sys.exit(f"Can't find {name}. Check the filename.")
    photo = load_photo(path)
    if photo is None:
        sys.exit(f"Can't read {name}. Retake this photo.")
    stickers = detect_stickers(photo)
    if len(stickers) != 9:
        sys.exit(f"Found {len(stickers)} stickers in {name}, expected 9. Retake this photo.")
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
    colors = []
    for sticker in stickers:
        colors.append(sticker_color(lab, sticker))
    return {"name": name, "labs": colors}


def get_centers(faces):
    centers = []
    for face in faces:
        centers.append({"lab": face["labs"][4]})
    return centers


def first_mismatch(matched):
    for i in range(6):
        if matched[i] != FACE_ORDER[i]:
            return i
    return None


def classify_face(face, refs):
    letters = ""
    for lab in face["labs"]:
        letters = letters + classify(lab, refs)
    return letters


def to_kociemba_face(letters, turns):
    for i in range(turns):
        letters = "".join(rotate90(letters))
    face_letters = ""
    for letter in letters:
        face_letters = face_letters + COLOR_TO_FACE[letter]
    return face_letters


def build_state(face_colors):
    state = ""
    for index in KOCIEMBA_ORDER:
        state = state + to_kociemba_face(face_colors[index], ROTATIONS[index])
    return state


def counts_ok(state):
    for face in "URFDLB":
        if state.count(face) != 9:
            return False
    return True


def print_grid(color, letters):
    print(f"{color} face:")
    for row in range(3):
        start = row * 3
        print("  " + letters[start] + " " + letters[start + 1] + " " + letters[start + 2])


if __name__ == "__main__":
    names = sys.argv[1:]
    if len(names) != 6:
        sys.exit("Usage: python scan.py G R B O W Y   (6 photos, in that face order)")

    references = compute_references(load_stickers())

    faces = []
    for name in names:
        faces.append(read_face(name))

    matched = match_centers(get_centers(faces), references)
    wrong = first_mismatch(matched)
    while wrong is not None:
        expected = FACE_ORDER[wrong]
        print(f"{faces[wrong]['name']} should be the {expected} face, but its center reads as {matched[wrong]}.")
        new_name = input(f"Type the {expected} face's filename (or q to quit): ").strip()
        if new_name == "q":
            sys.exit()
        faces[wrong] = read_face(new_name)
        matched = match_centers(get_centers(faces), references)
        wrong = first_mismatch(matched)

    refs = scan_references(get_centers(faces), matched, references)

    face_colors = []
    for face in faces:
        face_colors.append(classify_face(face, refs))

    state = build_state(face_colors)
    if not counts_ok(state):
        sys.exit("Invalid cube, reshoot.")
    try:
        solution = kociemba.solve(state)
    except Exception:
        sys.exit("Invalid cube, reshoot.")

    for i in range(6):
        print_grid(FACE_ORDER[i], face_colors[i])
        print()
    print(f"state: {state}")
    print("\nHold the cube with white on top and green facing you, then do:")
    print(solution)