# Balabit human-data experiments

Balabit is loaded only as human trajectory data in these experiments. Its
`public_labels.csv` describes legal/illegal account use, including imitated
impostor sessions; it does not label web bots. Do not use `is_illegal` as a
bot label. DB_GAN sessions are synthetic proxy-positive examples, not verified
real bots.

## Supervised Balabit-human + DB_GAN-synthetic training

Run from the project root:

```powershell
python scripts/train_mimnet.py `
  --balabit_human_dir data/Balabit/training_files `
  --synthetic_bot_dir dataset/DB_GAN `
  --out_dir runs/balabit_dbgan_aux_off `
  --normalize session `
  --no-use_aux `
  --steps_per_epoch 50
```

The trainer splits Balabit by account (so sessions from one user cannot appear
in both train and validation), reserves a deterministic DB_GAN trajectory
holdout before training, and caps steps per epoch so long Balabit sessions do
not create an impractically large epoch. Normalization is fitted on training
sessions only. Validation metrics and thresholds describe the Balabit-human
versus DB_GAN-proxy task, not verified bot detection. For a bounded smoke run,
append `--epochs 1 --steps_per_epoch 1 --window_len 128 --stride 128`.

Evaluate that checkpoint on held-out Balabit human sessions versus DB_GAN
synthetic proxy positives:

```powershell
python scripts/evaluate_mimnet_dbgan_cross_domain.py `
  --checkpoint runs/balabit_dbgan_aux_off/best_model.pt `
  --balabit_human_dir data/Balabit/test_files `
  --synthetic_bot_dir dataset/DB_GAN `
  --out results/balabit_dbgan_aux_off/dbgan_proxy.json
```

When the checkpoint contains a recorded DB_GAN holdout, this evaluator scores
only those reserved sessions and fails if any are missing from the supplied
dataset root.

To check transfer against actual web-bot labels, evaluate a checkpoint with
Balabit humans and the official phase-1 bot holdout. Use the matching test
annotation group for the checkpoint:

```powershell
python scripts/evaluate_mimnet_dbgan_cross_domain.py `
  --checkpoint runs/balabit_dbgan_aux_off/best_model.pt `
  --balabit_human_dir data/Balabit/test_files `
  --bot_dir runs/staged_phase1_moderate/test/bot `
  --out results/balabit_dbgan_aux_off/phase1_moderate_transfer.json
```

The Web Bot Detection holdout is the real-bot reference. Keep it untouched for
model selection and threshold tuning. Repeat with the advanced-bot holdout and
report each domain separately.

## Human-only anomaly baseline

This baseline learns the feature-summary distribution of Balabit training
humans. It selects an anomaly threshold from account-held-out Balabit
calibration sessions, then reports false alarms on Balabit test humans and
separately scores DB_GAN proxy positives. It can also evaluate the official
Web Bot Detection test human and bot directories:

```powershell
python scripts/evaluate_balabit_human_only.py `
  --balabit_train_dir data/Balabit/training_files `
  --balabit_test_dir data/Balabit/test_files `
  --synthetic_bot_dir dataset/DB_GAN `
  --web_human_dir runs/staged_phase1_moderate/test/human `
  --web_bot_dir runs/staged_phase1_moderate/test/bot `
  --out results/balabit_human_only/anomaly_transfer.json
```

Higher anomaly scores mean less like the Balabit training humans; they are not
calibrated bot probabilities. Synthetic-only performance must not be reported
as real-bot recall.

## Current bounded run

`runs/balabit_dbgan_experiment` contains a small execution check (10 epochs,
5 batches per epoch, reduced model width); its reports are under
`results/balabit_dbgan_experiment`. This validates the end-to-end pipeline,
not a deployment-ready training recipe:

- On 100 reserved DB_GAN sessions versus 1,611 Balabit test humans, the MIM-Net
  achieved ROC-AUC 0.999 and balanced accuracy 0.986 at its validation-selected
  threshold. This is only synthetic proxy separation.
- On the untouched phase-1 moderate-bot holdout (15 bots) versus the same
  Balabit human test sessions, ROC-AUC was 0.624, but recall was 0 at both
  tested thresholds. The current checkpoint is not a useful bot detector.
- The human-only Isolation Forest had DB_GAN ROC-AUC 0.9996, but ROC-AUC 0.0
  on the small real-bot holdout and flagged 52.7% of Balabit test sessions at
  a threshold calibrated for 5% false alarms on account-held-out Balabit
  sessions. These results indicate strong domain mismatch and unstable
  calibration; do not treat DB_GAN scores as evidence of real-bot detection.

The next meaningful experiment should use a longer, properly tuned training
run and report per-domain calibration and early-prefix performance, while
keeping the official Web Bot Detection test sessions untouched.
