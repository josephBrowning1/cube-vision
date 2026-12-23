"""
bulk_label.py - label many photos at once from a short sessions file.

Shooting protocol (follow it exactly):
  - A "state" is one scramble of the cube. A "session" is one state under one
    lighting condition: exactly 6 photos, one per face.
  - Always shoot the 6 faces in the order of FACE_ORDER (by center color:
    green, red, blue, orange, white, yellow) and hold each face the SAME WAY
    UP every session, so a face's 9 colors read the same in every photo of it.
  - Don't scramble the cube until every lighting session for that state is done.

sessions.csv (one line per session, written by you, in shooting order):
    state,lighting,first_photo,faces
    6,warm,,WGWOGGOWR ORYYRYGOG RWROBRYOW YBOYOBBYB GBGGWRBWB RBYWYROGW
    6,dim,,
    6,overhead,,

  - faces: the 6 face strings, read off the CUBE, in FACE_ORDER (green-center
    face first, then red, blue, orange, white, yellow), separated by
    spaces. Only needed on the first session of each state; leave it empty
    on later sessions of the same state and they reuse it.
  - first_photo: usually leave EMPTY. The script then takes the photos that
    aren't in labels.csv yet, in filename order, and gives each session the
    next 6. Fill it in only to force a session to start at a specific photo.

Checks run on every photo before anything is written:
  - detection finds exactly 9 stickers,
  - the center's measured color matches the face it should be,
  - the colors fit the label best as typed, not rotated (catches a face
    held a different way up).
  Flags are for you to look into; the labels still come from the cube.

Usage:
    python bulk_label.py            dry run: show the plan and the checks
    python bulk_label.py --write    also append the rows to labels.csv
"""
import os
import sys
import cv2

from check_labels import (
    LABELS_FILE,
    RAW_DIR,
    VALID_COLORS,
    VALID_LIGHTING,
    load_images,
    all_rotations,
)
from find_grid import load_photo, detect_stickers, sticker_color
from classify import load_stickers, compute_references, classify

SESSIONS_FILE = "sessions.csv"
FACE_ORDER = "GRBOWY"   # shooting order, by each face's center color


def load_sessions():
    sessions = []
    if not os.path.exists(SESSIONS_FILE):
        sys.exit(f"No {SESSIONS_FILE} found. Create it with the header line: state,lighting,first_photo,faces")
    with open(SESSIONS_FILE) as f:
        header = f.readline()
        if not header.strip():
            sys.exit(f"{SESSIONS_FILE} is empty. Its first line must be: state,lighting,first_photo,faces")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            faces = []
            if len(parts) > 3 and parts[3].strip():
                faces = parts[3].split()
            sessions.append({
                "state": parts[0].strip(),
                "lighting": parts[1].strip(),
                "first_photo": parts[2].strip(),
                "faces": faces,
            })
    return sessions


def check_session_format(sessions):
    problems = []
    known_faces = {}
    for s in sessions:
        if s["lighting"] not in VALID_LIGHTING:
            problems.append(f"state {s['state']}: unknown lighting '{s['lighting']}'")
        if s["faces"]:
            if len(s["faces"]) != 6:
                problems.append(f"state {s['state']}: {len(s['faces'])} face strings, expected 6")
            for i in range(len(s["faces"])):
                face = s["faces"][i]
                if len(face) == 9 and i < 6 and face[4] != FACE_ORDER[i]:
                    problems.append(
                        f"state {s['state']}: face {i + 1} is '{face}' with center {face[4]}, "
                        f"but face {i + 1} should be the {FACE_ORDER[i]}-center face (order {FACE_ORDER})"
                    )
                bad = False
                for letter in face:
                    if letter not in VALID_COLORS:
                        bad = True
                if len(face) != 9 or bad:
                    problems.append(f"state {s['state']}: bad face string '{face}'")
            known_faces[s["state"]] = s["faces"]
        elif s["state"] not in known_faces:
            problems.append(f"state {s['state']}: no face strings given before this session")
        else:
            s["faces"] = known_faces[s["state"]]
    return problems


def sorted_photos():
    photos = []
    for name in os.listdir(RAW_DIR):
        lower = name.lower()
        if lower.endswith(".jpeg") or lower.endswith(".jpg") or lower.endswith(".png"):
            photos.append(name)
    photos.sort()
    return photos


def predict_colors(photo, references):
    stickers = detect_stickers(photo)
    if len(stickers) != 9:
        return None
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
    predicted = ""
    for sticker in stickers:
        predicted = predicted + classify(sticker_color(lab, sticker), references)
    return predicted


def count_matches(a, b):
    matches = 0
    for i in range(9):
        if a[i] == b[i]:
            matches = matches + 1
    return matches


def check_photo(filename, expected, references):
    photo = load_photo(os.path.join(RAW_DIR, filename))
    if photo is None:
        return "can't read photo"
    predicted = predict_colors(photo, references)
    if predicted is None:
        return "detection didn't find 9 stickers (row still written; check the photo)"
    if predicted[4] != expected[4]:
        return f"center measures as {predicted[4]}, expected {expected[4]} - wrong face or order slipped?"

    as_typed = count_matches(predicted, expected)
    if as_typed < 7:
        return f"only {as_typed}/9 colors match the label - wrong label or wrong photo?"
    best_other = 0
    rotations = all_rotations(expected)
    for k in range(1, 4):
        score = count_matches(predicted, rotations[k])
        if score > best_other:
            best_other = score
    if best_other >= as_typed + 3:
        return f"fits a rotated version better ({best_other}/9 vs {as_typed}/9) - held a different way up?"
    return None


if __name__ == "__main__":
    write = "--write" in sys.argv

    sessions = load_sessions()
    if len(sessions) == 0:
        sys.exit(f"{SESSIONS_FILE} has no sessions yet. Add one line per session under the header.")
    problems = check_session_format(sessions)
    if problems:
        for p in problems:
            print(f"[sessions] {p}")
        sys.exit("Fix sessions.csv first.")

    photos = sorted_photos()
    already_labeled = []
    for img in load_images():
        already_labeled.append(img.filename)

    references = compute_references(load_stickers())

    unlabeled = []
    for name in photos:
        if name not in already_labeled:
            unlabeled.append(name)
    print(f"{len(unlabeled)} photos in {RAW_DIR} aren't in {LABELS_FILE} yet.")
    if len(unlabeled) != 6 * len(sessions):
        print(f"WARNING: {len(sessions)} sessions need {6 * len(sessions)} photos. "
              f"An extra or missing photo shifts every session after it.")

    rows = []
    flags = 0
    next_index = 0
    for s in sessions:
        if s["first_photo"]:
            if s["first_photo"] not in unlabeled:
                sys.exit(f"state {s['state']} / {s['lighting']}: {s['first_photo']} isn't an unlabeled photo in {RAW_DIR}")
            next_index = unlabeled.index(s["first_photo"])
        block = unlabeled[next_index:next_index + 6]
        next_index = next_index + 6
        if len(block) < 6:
            sys.exit(f"state {s['state']} / {s['lighting']}: ran out of photos (only {len(block)} left)")

        print(f"\nstate {s['state']} / {s['lighting']}:")
        for i in range(6):
            filename = block[i]
            expected = s["faces"][i]
            flag = check_photo(filename, expected, references)
            if flag is None:
                print(f"  {filename}  {expected}  ok")
            else:
                print(f"  {filename}  {expected}  CHECK: {flag}")
                flags = flags + 1
            rows.append(f"{filename},{s['state']},{s['lighting']},{expected}")

    print(f"\n{len(rows)} new rows, {flags} flagged.")
    if not write:
        print("Dry run - nothing written. Fix any flags, then run with --write.")
        sys.exit()

    with open(LABELS_FILE) as f:
        existing = f.read()
    with open(LABELS_FILE, "a") as f:
        if existing and not existing.endswith("\n"):
            f.write("\n")
        for row in rows:
            f.write(row + "\n")
    print(f"Appended {len(rows)} rows to {LABELS_FILE}. Now run python check_labels.py.")