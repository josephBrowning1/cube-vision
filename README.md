# cube-vision

Reads a 3x3 Rubik's cube from six phone photos, one per face, and prints a solution. Detection and color classification are classical computer vision in Python/OpenCV. Solving is done by the `kociemba` package, an implementation of Kociemba's two-phase algorithm. I didn't write the solver.

![cube-vision demo](docs/demo.gif)

## Features

- `scan.py` takes six photos and prints each face as a 3x3 grid, the 54-letter cube state, and a solution in standard move notation.
- Stops with the filename when a photo doesn't yield exactly 9 stickers, and asks for a different file when a photo's center isn't the expected face.
- Rejects impossible cube states (wrong color counts, or states the solver can't solve).
- Color classification calibrates to each scan's lighting using the six center stickers, so it doesn't depend on the lighting it was trained under.
- Evaluation scripts for detection and both classifiers, run against a hand-labeled dataset of 52 photos.

## How it works

### Finding the stickers (`find_grid.py`)

`load_photo` resizes each photo so its longest side is 800 px. `sticker_mask` converts to LAB and marks a pixel as sticker if its chroma (distance from neutral in the a/b plane) is above `CHROMA_MIN = 20`, or its lightness is above `L_MIN = 100`. The second condition is there because white stickers have almost no chroma. The cube body is black plastic, low on both, so stickers come out as white islands separated by black borders. LAB is used instead of HSV because HSV hue wraps around at red, and red and orange are the two colors that often get mixed up.

`clean_mask` applies a 5x5 morphological opening to remove speckles. `find_regions` gets contours with `cv2.RETR_CCOMP` and keeps only outer boundaries (`parent == -1`). That returns every white blob, including stickers nested inside a bright background. It drops regions smaller than 0.2% of the image (`MIN_AREA_FRACTION`) and regions whose bounding box touches the image edge. For each remaining region it records area, aspect ratio, and fill (area divided by the area of its minimum rotated rectangle).

`filter_stickers` keeps regions with aspect > 0.7 and fill > 0.8, takes the median area of those, and keeps the ones within 60% of it. Using the median rather than a fixed size means the photo can be taken at any distance. If exactly 9 survive, `sort_grid` sorts them by y, splits them into rows of 3, and sorts each row by x. This works as long as the face isn't rotated more than about 26.6° in the photo; past that, rows start to overlap in y.

`sticker_color` takes the median LAB value of a square patch covering the middle 40% of each sticker. The median ignores glare spots and the logo on the white center.

### Reading the colors (`classify.py`, `center_classify.py`)

The baseline in `classify.py` computes one reference per color, the per-channel median LAB of every training sticker with that label, and labels each sticker by Euclidean distance to the nearest reference.

That fails when lighting changes: under a dim lamp, orange stickers measured (121, 186, 172) while red under a warm lamp measured (115, 186, 173). To work around this, `center_classify.py` uses the fact that every scan contains one center of each color. `match_centers` tries all 720 assignments of the six centers to the six colors and keeps the one with the smallest total distance to the training references, so it never reads the labels. `scan_references` takes the median difference between each center and its matched reference as the scan's lighting shift, moves every reference by that shift, and then replaces each color's reference with that scan's actual center. Stickers are then classified against those references.

### Building the cube state (`scan.py`)

The photos have to be taken in a fixed sequence: white on top and green facing the camera, then green, a `y` turn for red, blue, and orange, `x'` for white, and `y2` for yellow. Because of that sequence, the four side faces are photographed with white at the top, and white and yellow are photographed with red at the top. The Kociemba format requires U with B at the top and D with F at the top, so `to_kociemba_face` applies `rotate90` (from `check_labels.py`) once to each of those two faces. It then renames colors to face letters (white → U, green → F, and so on), and `build_state` puts the faces in URFDLB order (`KOCIEMBA_ORDER = [4, 1, 0, 5, 3, 2]`). `counts_ok` checks that there are 9 of each letter before calling `kociemba.solve`, and if the solver raises, the scan is reported as invalid.

## What didn't work

The mask threshold took the most trial and error. With `CHROMA_MIN` at 25, 13 of 22 photos detected correctly. At 17, only 10, because a wood desk in dim light floods the mask. At 20, 16. The margin at 20 is thin: washed-out blue under a warm lamp measures about 22, and black borders reach about 12. Next I tried Otsu's method, which picks the threshold automatically for each photo. It builds a histogram of the photo's chroma values and chooses the cutoff that splits them into two groups with the least spread inside each group. That works when the pixels form two clear clusters, here background and stickers. Run per photo, it was worse. It cut at 33 on one photo, through the dark blue stickers, because sticker chroma ranges from about 30 to over 70 instead of forming one cluster. Running Otsu again inside a box around the cube fixed 0 of 6 failures. I kept the fixed threshold at 20 and made the region filtering stricter instead. That threshold result, together with the orange/red overlap, is why classification compares against the scan's own centers instead of fixed values.

The 16/22 was also wrong. Two backlit photos had passed with 9 garbage regions, so the real number was 14. `evaluate_detection.py` only counts regions.

Photos on a light gray mat dropped detection to 1 of 6. I had been using `RETR_EXTERNAL`, which only returns outermost contours. A bright background is one blob with the cube as a hole in it, so the stickers inside were never returned. It had only worked on my black mousepad. After switching to `RETR_CCOMP`, the mat's texture produced more square specks than there were stickers, which pulled the median area down to speck size, so the size filter dropped the real stickers. The minimum-area cutoff fixed that. Together, the two changes took the original photos from 14/22 to 17/22 and the mat photos to 6/6. The edge rule came last, after a handheld photo picked up a background region as a tenth sticker.

## Results

Labels were read off the physical cube, not taken from the classifier's predictions, and `check_labels.py` verifies each scan has 9 of every color and 6 different centers. Scramble 4 is the test set. It was shot under four lightings after `find_grid.py` was frozen and evaluated once.

Detection: 24/24 on scramble 4, 23/24 on the development scrambles (1, 2, 3, 5), and 0/4 on a backlit stress test.

| Train | Test | Baseline | Center-reference |
|---|---|---|---|
| scrambles 1–2 (warm) | scramble 3 dim, 45 stickers | 80.0% | 95.6% |
| scrambles 1, 2, 5 (warm) | scramble 3 dim, 54 stickers | 68.5% | 96.3% |
| scrambles 1, 2, 5 (warm) | scramble 4 dim, 54 stickers | 98.1% | 98.1% |
| scrambles 1, 2, 3, 5 | scramble 4, all lightings, 216 stickers | 99.1% | 99.5% |

Scramble 3 is the dim scan I designed center-reference around, so the first two rows are development results. On it, adding more warm training photos made the baseline worse, because the references moved further toward warm light; 8 of the 9 dim oranges were classified as red. The scramble 4 dim photos weren't dark enough to push orange into red's range, so both methods scored the same there. I had predicted 80% and 95%. So the advantage of center-reference is shown on one scan. With dim in the training set, the baseline is already at 99%, including on daylight, flash, and overhead light, none of which it was trained on.

## Installation

```
pip install -r requirements.txt
```

Requires `opencv-python`, `numpy`, and `kociemba`.

## Usage

```
python scan.py data/samples/IMG_8418.jpeg data/samples/IMG_8419.jpeg data/samples/IMG_8420.jpeg data/samples/IMG_8421.jpeg data/samples/IMG_8422.jpeg data/samples/IMG_8423.jpeg
```

Pass the six photos in G, R, B, O, W, Y order, as paths from wherever they're saved. The last lines of the output are the cube state and the solution:

```
state: DBURURLLLFFRRRDRLDUDDBFBRRUBDFUDFUFRBUFLLLBBDBDLFBUFUL

Hold the cube with white on top and green facing you, then do:
U B D2 F' U2 L D2 R L2 B U' L2 F2 D2 L2 U' B2 D2 R2
```

`python find_grid.py <photo>` shows the mask, every region, and the regions kept as stickers, and prints each region's area, aspect, and fill.

The evaluation scripts need the full photo set, which isn't in the repo. `evaluate_detection.py` reports detection per lighting condition. `extract_stickers.py` rebuilds `stickers.csv` from the photos and `labels.csv`. `classify.py` and `center_classify.py` print accuracy, a confusion matrix, and each mistake. The train/test split is set by `TRAIN_SCRAMBLES`, `TEST_SCRAMBLES`, and `TEST_LIGHTING` in `classify.py`.

## Project structure

| File | Purpose |
|---|---|
| `find_grid.py` | Mask, regions, filters, grid order, color sampling |
| `classify.py` | Baseline classifier; shared loading and split functions |
| `center_classify.py` | Center-reference classifier |
| `scan.py` | Six photos to cube state to solution |
| `evaluate_detection.py` | Detection rate per lighting |
| `extract_stickers.py` | Builds `stickers.csv`: one row per sticker with label and LAB |
| `check_labels.py` | Validates `labels.csv`; also holds `rotate90` |
| `bulk_label.py` | Labels a photo session from six face strings in `sessions.csv` |
| `sticker_probe.py` | Click a photo to read LAB values; uses a 15x15 mean, not the pipeline's median |
| `labels.csv`, `stickers.csv` | Labels per photo and measured colors per sticker |

## Limitations

The test set is one scramble photographed in four lightings, so its 216 stickers are 54 stickers seen four times. Backlit photos still fail detection. On the test set, the remaining classification errors are all red/orange: 2 under flash for the baseline, 1 in dim for both methods. Under a warm desk lamp, glare can push yellow toward white; in one demo run, two yellow stickers were read as white. Each face also has to be photographed straight on: photos taken at an angle, with a second face visible, fail detection. `scan.py` can't tell when a face was photographed in the wrong orientation; the cube usually comes out impossible and gets rejected, but it can't say which face to retake.
