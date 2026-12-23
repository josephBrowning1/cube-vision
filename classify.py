"""
classify.py - baseline sticker color classifier (nearest reference color).

Each color's reference is the per-channel median L, a, b of its training
stickers. A sticker is classified as the color whose reference is closest
in LAB space.

Usage:  python classify.py
"""
import numpy as np

STICKERS_FILE = "stickers.csv"
COLORS = "WYROGB"
TRAIN_SCRAMBLES = ["1", "2", "3", "5"]
TEST_SCRAMBLES = ["4"]
TEST_LIGHTING = []   # empty list = test on every lighting


def load_stickers():
    stickers = []
    with open(STICKERS_FILE) as f:
        next(f)  # skip the header line
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            stickers.append({
                "filename": parts[0],
                "scramble": parts[1],
                "lighting": parts[2],
                "position": int(parts[3]),
                "label": parts[4],
                "lab": np.array([float(parts[5]), float(parts[6]), float(parts[7])]),
            })
    return stickers


def split_by_scramble(stickers, scrambles):
    selected = []
    for sticker in stickers:
        if sticker["scramble"] in scrambles:
            selected.append(sticker)
    return selected


def split_by_lighting(stickers, lightings):
    if len(lightings) == 0:
        return stickers
    selected = []
    for sticker in stickers:
        if sticker["lighting"] in lightings:
            selected.append(sticker)
    return selected


def compute_references(train):
    references = {}
    for color in COLORS:
        values = []
        for sticker in train:
            if sticker["label"] == color:
                values.append(sticker["lab"])
        if values:
            references[color] = np.median(np.array(values), axis=0)
    return references


def classify(lab, references):
    best_color = None
    best_distance = None
    for color in references:
        distance = np.linalg.norm(lab - references[color])
        if best_distance is None or distance < best_distance:
            best_color = color
            best_distance = distance
    return best_color


def evaluate(test, references):
    correct = 0
    confusion = {}
    mistakes = []
    for sticker in test:
        predicted = classify(sticker["lab"], references)
        key = (sticker["label"], predicted)
        confusion[key] = confusion.get(key, 0) + 1
        if predicted == sticker["label"]:
            correct = correct + 1
        else:
            mistakes.append((sticker, predicted))
    return correct, confusion, mistakes


def print_confusion(confusion):
    print("\nconfusion (rows = true, columns = predicted):")
    print("     " + "  ".join(COLORS))
    for true_color in COLORS:
        line = f"  {true_color}  "
        for predicted_color in COLORS:
            count = confusion.get((true_color, predicted_color), 0)
            line = line + f"{count}  "
        print(line)


if __name__ == "__main__":
    stickers = load_stickers()
    train = split_by_scramble(stickers, TRAIN_SCRAMBLES)
    test = split_by_scramble(stickers, TEST_SCRAMBLES)
    test = split_by_lighting(test, TEST_LIGHTING)

    references = compute_references(train)
    print("reference colors (median L, a, b):")
    for color in references:
        L, a, b = references[color]
        print(f"  {color}: L={L:.0f}  a={a:.0f}  b={b:.0f}")

    correct, confusion, mistakes = evaluate(test, references)
    print(f"\ntrain: {len(train)} stickers (scrambles {TRAIN_SCRAMBLES})")
    print(f"test:  {len(test)} stickers (scrambles {TEST_SCRAMBLES}, lighting {TEST_LIGHTING})")
    print(f"accuracy: {correct}/{len(test)} = {100 * correct / len(test):.1f}%")

    print_confusion(confusion)

    print("\nmistakes:")
    for sticker, predicted in mistakes:
        L, a, b = sticker["lab"]
        print(
            f"  {sticker['filename']} pos {sticker['position']}: "
            f"true {sticker['label']}, predicted {predicted}  "
            f"(L={L:.0f} a={a:.0f} b={b:.0f})"
        )