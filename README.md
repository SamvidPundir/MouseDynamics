# Bot Detection from Mouse Dynamics

Telling a person from a bot using only the **first 0.5–2 seconds of mouse movement**, with no CAPTCHA puzzle.

B.Tech project, Mehta Family School of Data Science and Artificial Intelligence, IIT Guwahati.
Author: Samvid Pundir. Supervisor: Prof. Suresh Sundaram.

## Problem

Many bots now move the cursor like a person, and picture CAPTCHAs put the burden on real users. We want a check that runs quietly in the background, using only the cursor stream `(x, y, t)`, and meets four requirements:

| | Requirement |
|---|---|
| R1 | Decide within 0.5–2 s |
| R2 | Work on bot programs and devices not seen in training |
| R3 | Flag at most 5 in 100 real people |
| R4 | Run on a normal CPU |

## Models

**Multi-View Transformer (MVT, `MIMNet` in the code, 184k parameters).** It reads each prefix in two views, the raw cursor path and engineered kinematics such as speed and curvature. Each view has a Transformer encoder with Time2Vec timing, and the two are combined by gated fusion. Training uses binary cross-entropy plus supervised contrastive loss.

![MVT architecture](assets/arch_mvt.png)

**Motor Prior Network (MoPE-Net, 62k parameters).** A GRU, pretrained on human movement only, predicts a 5-component bivariate Gaussian mixture over the next step. How surprising each real step is gives a typicality score. That score, the GRU state and a dilated causal CNN feed a leaky evidence accumulator, which updates the bot probability after every event.

![MoPE-Net architecture](assets/arch_mope.png)

**Gradient-boosted baseline (LightGBM).** Kinematic statistics of the prefix, about 1,000 trees.

All three are trained **multi-task**: web browsing data and a circle-drawing task, with a task flag. Training on one dataset alone made the models learn shortcuts: the same timing feature pointed in opposite directions on the two datasets.

## Key results

| Test | Result |
|---|---|
| Unseen bot generators (each generator held out in turn, 0.5–2 s) | AUC 0.85–0.89 across models |
| GAN bots, MVT | AUC 0.98, 92% caught with 5% of people flagged |
| Bots that imitate human motion (NaturalMouseMotion), MoPE-Net | AUC 0.87 at 2 s, best of the three |
| Unseen devices, MVT | AUC above 0.90 |
| Threshold on an unseen device | up to 23% of people flagged, so each site needs its own calibration |

![Generator holdout](results/figures/16_generator_holdout_three.png)
![Device holdout](results/figures/17_device_holdout.png)

**Limitations.**
- **Few humans:** the web datasets contain few distinct human users.
- **Research bots only:** all bots come from research or public libraries.
- **Circle task:** the circle-drawing data is a fixed task, not free movement.
- **Not deployed:** nothing has been tested on live website traffic.

## Repository layout

```
├── src/                  importable code
│   ├── model/            MVT (mim_net.py), LightGBM features and model (gbm_model.py)
│   ├── mope/             MoPE-Net: features, model, losses, training, evaluation
│   ├── dataset/          dataset loaders and the windowed PyTorch dataset
│   ├── preprocessing/    prefix construction and MVT features
│   └── features/         trajectory parsing and cleaning
├── scripts/              training, evaluation, aggregation and figure scripts
├── demo/                 live browser demo (scores your mouse movement on CPU)
├── tests/                pytest suite
├── configs/              reference hyperparameters of the reported models
├── checkpoints/          final multi-task models (about 2 MB)
├── results/              summary JSONs and figures
├── assets/               architecture diagrams
└── data/                 datasets go here (not included, see data/README.md)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # makes the src/ packages importable
pytest                           # run the test suite
```

Everything runs on a CPU; no GPU is needed.

## Data

The datasets are not redistributed. See [data/README.md](data/README.md) for sources and the expected folder layout.

## Reproducing the main results

Run from the repository root after placing the data:

```bash
# Multi-task models, per-generator 5-fold holdout (repeat with --seed 1..4 for GBM)
python scripts/train_multitask_gbm.py    --seed 0 --out results/multitask_gbm/seed_0.json    --model_dir runs/multitask_gbm_seed_0
python scripts/train_multitask_mimnet.py --seed 0 --out results/multitask_mimnet/seed_0.json --model_dir runs/multitask_mimnet_seed_0
python scripts/train_multitask_mope.py   --seed 0

# Aggregate and compare
python scripts/aggregate_multitask_gbm.py --report_dir results/multitask_gbm --out results/multitask_gbm/summary.json
python scripts/compare_multitask.py

# Phase-2 transfer and report figures
python scripts/evaluate_phase2.py
python scripts/make_btp_figures.py
```

## Live demo

```bash
python demo/server.py            # then open http://127.0.0.1:8765
```

The page streams your cursor events to a local server, which scores sliding windows with the shipped GBM and MVT checkpoints. It is a feasibility demo only: its recordings were not used for any reported result.

## Datasets used

- C. Iliou et al., "Detection of Advanced Web Bots by Combining Web Logs with Mouse Behavioural Biometrics", *Digital Threats: Research and Practice* 2(3), 2021 (Phase-1 and Phase-2).
- C. Grandmont, DELBOT-Mouse, https://github.com/chrisgdt/DELBOT-Mouse, 2022.
- Á. Fülöp et al., Balabit Mouse Dynamics Challenge Data Set, https://github.com/balabit/Mouse-Dynamics-Challenge, 2016.
- C. Shen, Z. Cai, X. Guan and R. A. Maxion, "Performance Evaluation of Anomaly-Detection Algorithms for Mouse Dynamics", *Computers & Security* 45, 2014 (ShenStatic).

## Licence

No licence is granted. The code is published for viewing and reference; all rights are reserved by the author.
