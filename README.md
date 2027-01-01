# How good must a drone image be to map roofs? A Bosila test

How do pixel size and image damage change roof mapping in a dense part of Dhaka?

**Status: partly checked.** The roof labels began as a first-pass draft. I then checked 96 of the 362 test pieces, which cover about 63% of the labelled test area. The training labels are still unchecked drafts, so the scores are not final accuracy.

## What was done

A U-Net (ResNet34, ImageNet weights) was trained on a 300 x 300 m clip of Bosila at 5, 10, 15 and 25 cm pixels, three runs each. The coarse images were made from the sharp one. A separate part of the clip was kept for testing.

## Result (mean IoU, 0 to 100, higher is better)

| Pixel size | Taught at the same size (lowest to highest) | Taught only on 5 cm |
|---|---|---|
| 5 cm | 58 (54 to 60) | 58 |
| 10 cm | 54 (53 to 56) | 48 |
| 15 cm | 54 (53 to 55) | 44 |
| 25 cm | 50 (45 to 54) | 26 |

- The label check lowered the scores by 3 to 6 points (they were 61, 60, 60 and 55). I agreed with the draft on 60 of the 63 pieces that had a draft label, and on 61 after a second look at one piece. The drop has two causes. Counting 30 unclear pieces that were left out before took off about 2 points at every size. Changing 2 pieces from construction to concrete and metal sheet took off 1 point at 5 cm and 3 to 5 points at the coarser sizes.
- So the gap between 5 cm and 10 to 15 cm rests mostly on those 2 pieces. Without them the scores are 59, 58, 59 and 53. The models were taught with the draft labels' meaning of construction, which may differ from mine.
- Real warped edges (26 marked): about 3 points more mistakes than on similar clean edges, but no single run shows a clear effect (ranges from -6 to +14).
- Artificial damage: wrong pixels inside the damaged spots rose from 18% to 22% with blur, 21% with streaks and about 50% with holes.

![Scores by pixel size and damage](results/fig_quality.png)

## Limits

One small area, labels only partly checked, and only by me, and coarse images that were made from a sharp one. Real 15 cm photos may be worse.

## Files

- `labels/bosila_roofs.gpkg`: the roof labels for QGIS. `checked` is `yes` for the 96 pieces I checked, and `label_draft` keeps the draft label.
- `labels/checked_answers.json`: my answers from the check.
- `results/`: scores and the figure. `rescore.json` has the scores on draft and checked labels. The `r_*.json` files are the first scores, on draft labels.
- `code/`: scripts.

## Run it

The drone image is not included. To run the code, you need two files:

- `data/bosila_clip_300m.tif`: the drone image
- `weights/r34z.pth`: the ResNet34 ImageNet weights. Download `resnet34-43635321.pth` from the timm GitHub releases, then load it and save it again with `torch.save`.

```
pip install -r requirements.txt
mkdir -p work/out && cd work
python ../code/prep.py               # image and labels on one grid
python ../code/train.py              # 12 runs, 8 minutes or more each on 4 CPUs
python ../code/smear.py              # warped edges
python ../code/smear_an.py
python ../code/synth.py              # artificial damage
python ../code/rescore.py            # needs a grid made from `label_draft`
python ../code/fig.py
```
