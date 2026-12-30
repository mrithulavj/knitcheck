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

- **No model here has been trained on real fabric yet.** FabriD has to be downloaded by hand (below). Both bundled models were trained on *synthetic* rendered knit fabric, and the app says so wherever it shows a result.
- All experiments have been run on synthetic fabric (results below). They compare the methods and do not predict accuracy in a mill.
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

### Results on synthetic fabric

200 images per group, 70 of them defect-free. Full figures with confidence intervals: `results/synthetic/`.

| Test fabrics | YOLO recall | YOLO false alarms | Anomaly recall | Anomaly false alarms |
|---|---|---|---|---|
| Seen in training | 99.5% | 0% | 68.4% | 4.3% |
| New colours | 100% | 0% | 72.1% | 51.4% |
| New structures | 79.4% | 8.6% | 62.7% | 71.4% |
| New patterns | 72.8% | 37.1% | 56.4% | 98.6% |

False alarms are the share of defect-free images with at least one box. On new patterns YOLO's box precision is only 6%, because it marks every dot of dotted fabric (2,563 of its 2,673 boxes).

- **New order:** with 20 images of the new fabric, YOLO (labelled images) reached 83% to 98% recall and the anomaly model (defect-free images) cut false alarms from 100% to 3% or less.
- **Real photographs:** on 24 images from [msminhas93/FabricDefect](https://github.com/msminhas93/FabricDefect), YOLO located 4 defects; the anomaly model overlapped 20 but drew 287 boxes. Synthetic training does not transfer to real fabric.

The anomaly box method, the YOLO threshold rule and the motion estimate were corrected after a first test run, and the affected experiments were rerun.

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
- The anomaly model misses most defects on striped fabric, even after adapting to it (34% to 42% recall).
- Roll counting is not exact: YOLO added 3 extra records on each 12-defect synthetic roll of a seen fabric.
- One training seed per model; small differences between results are not meaningful.

## Licences

Ultralytics YOLO is AGPL-3.0; commercial use in a closed product needs their licence. FabriD is CC BY 4.0 (Ahmed et al., doi:10.17632/vncdwps24r.3). The ResNet-18 weights come from the timm project.
