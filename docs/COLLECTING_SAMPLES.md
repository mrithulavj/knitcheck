# Collecting fabric samples at a mill

The purpose is to add real Tiruppur production fabric to training and, above all, to the unseen-fabric test.

## What to photograph

- For every production order: at least 40 defect-free photos and as many defects as you can find.
- Hold the camera as it will be mounted for inspection: straight above, same height, same lighting. Note the height.
- Fill the picture with fabric. Avoid table edges, hands and shadows.
- Cover the variety that production really has: single jersey, rib, interlock, pique, terry; dark and light shades; stripes and melange.
- Photograph the same defect once or twice, not ten times. Repeats add little and must stay in one split.
- Get the mill's permission, and leave buyer names and labels out of the pictures.

## Folder layout

```
mill_samples/
  images/      0001.jpg ...
  labels/      0001.txt ...      YOLO format, from CVAT, Label Studio, LabelImg or Roboflow
  metadata.csv
```

`metadata.csv`

| file | order_id | colour | structure | pattern | role |
|---|---|---|---|---|---|
| 0001.jpg | ORD-118 | navy | jersey | solid | clean |
| 0002.jpg | ORD-118 | navy | jersey | solid | |

- `role` is `clean` for a photo you have checked and found free of defects. Any other photo needs a label file; the import stops if one is missing.
- `order_id` decides the split: a whole order goes to training or to testing, never both.

Class ids in the label files: `0` needle mark, `1` hole, `2` stain, `3` missing yarn.

## Labelling rules

- One tight box per defect. For a needle line, one box around the visible run of marks.
- FabriD marks each needle puncture separately. If you combine both datasets, choose one convention and relabel the other, or compare them separately.
- Two people should label a shared set of 50 photos and compare. If they disagree often, fix the rules before labelling the rest.

## Import

```bash
python scripts/prepare_data.py local --src path/to/mill_samples
```

```bash
python scripts/prepare_data.py merge --names fabrid local --out combined
```
