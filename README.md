# KnitCheck

Fabric defect detection for knitwear units: a camera looks at moving fabric, defects are located and counted once each, and every roll gets a report (CSV and PDF). Research prototype.

It implements and compares two approaches:

| | Model A: YOLO | Model B: anomaly detection (PatchCore) |
|---|---|---|
| Learns from | images with labelled defects | defect-free images only |
| Output | box, category, confidence | box and heatmap, no category |
| New fabric | fine-tune on labelled images | rebuild the memory bank from a few clean frames |

Categories: needle mark, hole, stain, missing yarn.

## Status

- **No model here has been trained on real fabric yet.** FabriD has to be downloaded by hand (below). The bundled anomaly model was trained on *synthetic* rendered knit fabric, and the app says so wherever it shows a result.
- YOLO training on the synthetic data and the experiments are still running. Until `results/` exists, there are no accuracy figures to quote.
- Webcam and phone-camera input are implemented but have not been tried on physical hardware.
- The FabriD importer was tested on an imitation of the published export format, not on the real file.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app/main.py
```

The app opens with a sample video. Without a trained model it offers **demo mode**: hand-written image rules, labelled as such on screen and in every report.

## Train on FabriD

1. Download the zip in a browser from [Mendeley Data](https://data.mendeley.com/datasets/vncdwps24r/3) (CC BY 4.0, about 190 MB). The site blocks scripted downloads.
2. Prepare it, train and evaluate:

```bash
python scripts/prepare_data.py fabrid --src path/to/FabriD.zip
```

```bash
python scripts/train_anomaly.py --data fabrid
```

```bash
python scripts/train_yolo.py --data fabrid --config configs/fabrid.yaml
```

```bash
python scripts/evaluate.py --model fabrid --config configs/fabrid.yaml
```

`configs/fabrid.yaml` uses larger images, because [an audit of a related release](https://github.com/usamazaheer166/TextileGuard-AI/blob/main/DATASET_AUDIT.md) found that a typical needle mark covers about 0.015% of the picture. Use a GPU.

The export's own train/valid/test folders are ignored: that audit found the same scenes on both sides of the split. KnitCheck groups photos by original file, by capture burst (under 30 s apart) and by near-duplicate hash, and gives each group to one split. FabriD does not record colour or texture, so both are estimated from the image and some are held out as "unseen fabric". Treat those groups as approximate.

Local samples from Tiruppur units: see [docs/COLLECTING_SAMPLES.md](docs/COLLECTING_SAMPLES.md).

## Synthetic data

`python scripts/prepare_data.py synthetic` renders knit structures with known defects. One factor changes per test set: colour (green, mustard, pink, teal), structure (pique, interlock, terry) or pattern (stripe, melange, dots). It makes the pipeline testable and the comparison controlled. It is not evidence of accuracy in a mill.

## Experiments

`python scripts/evaluate.py --model synthetic` writes JSON files that the *Model performance* page displays.

| Experiment | Question |
|---|---|
| comparison | precision, recall, mAP (YOLO), false positive rate, missed defects, latency; on seen and unseen fabrics |
| lighting | the same images under simulated dim, bright, warm, side and spot light |
| adaptation | a new production order: accuracy before and after adapting with 5, 20 and 40 images |
| speed | highest fabric speed, limited by motion blur or by frame rate |
| rolls | whole synthetic rolls with known defects: found, counted twice, position error |

A defect counts as found when a box overlaps it with IoU of at least 0.1, ignoring category, so that both models are scored the same way. The YOLO threshold is chosen on validation data, the anomaly threshold on defect-free validation images.

## Using a camera

- **Webcam:** choose *Laptop webcam*. The app must run on the computer the camera is attached to.
- **Phone:** install an IP camera app, join the same Wi-Fi, choose *Phone camera* and enter the video address the app shows. Fix the phone above the table and pull the fabric beneath it.
- Measure the fabric length visible in the picture and enter it under *Position and camera*. All positions and sizes depend on it.
- Position is measured from the images, or from a machine speed that you enter.

## Structure

```
app/                    Streamlit dashboard
configs/                settings
knitcheck/data/         importers, splits, preprocessing, augmentation, synthetic fabric
knitcheck/models/       PatchCore, model cards
knitcheck/training/     YOLO and PatchCore training
knitcheck/inference/    detectors behind one interface, demo mode
knitcheck/inspection/   camera and video input, motion, tracking, grading, storage
knitcheck/evaluation/   metrics, experiments, charts
knitcheck/reports/      CSV and PDF
scripts/                command-line entry points
```

Tests: `python -m pytest`

## Limits

- The four-point grade covers only the width in view and is indicative.
- Image-based position fails if fabric moves more than about 40% of the picture between analysed frames.
- One training seed per model; small differences between results are not meaningful.

## Licences

Ultralytics YOLO is AGPL-3.0; commercial use in a closed product needs their licence. FabriD is CC BY 4.0 (Ahmed et al., doi:10.17632/vncdwps24r.3). The ResNet-18 weights come from the timm project.
