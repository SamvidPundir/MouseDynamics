# MoPE-Net

MoPE-Net is a separate, causal model path; it does not extend or reuse MIM-Net.
The initial implementation uses Branch A (a two-layer GRU motor prior with a
five-component bivariate Gaussian mixture for displacement and a Gaussian
head for log inter-event time) and Branch C (four causal depthwise-separable
convolution blocks). Branch B stroke parsing is intentionally deferred.

## Data audit findings

- Phase 1 has separate moderate-bot and advanced-bot annotation groups. Each
  group has 70 training annotations (35 humans and 35 bots) and 30 test
  annotations (15 humans and 15 bots); the official train/test session-ID
  overlap is zero in each group, and all referenced movement JSON files were
  present during the audit. Human session IDs can appear in both groups, so
  the loader deduplicates identical records and fails if a repeated ID has
  conflicting content or labels.
- Phase 1 movement JSON exposes `mousemove_times` and
  `mousemove_total_behaviour`, which align the move coordinates and timestamps.
  `total_behaviour` also contains click tokens, but there is no corresponding
  timestamp for each click. The initial event contract therefore uses only
  timestamped move events and omits event type rather than guessing alignment.
- Phase 1 does not provide fixed viewport metadata in the movement JSON. The
  initial feature builder uses a fixed pixel scale (default 20 px) and no
  absolute coordinates; this is a known source-domain sensitivity to validate.
- Phase 2 annotation files contain 112 rows each, but are not separated into
  train/test files. IDs include suffixes such as `_0` and `_1`, while the
  movement data is stored as large JSONL records with base `session_id`,
  `unique_id`, per-event client dimensions, and visited-URL fields. A suffix
  cannot safely be stripped to map labels to full records without clarifying
  whether it denotes a session segment/task. Phase 2 is not loaded by the
  initial trainer until that mapping is verified.
- The local BeCAPTCHA tree contains 500 DB_GAN raw files (499 non-empty) with
  matching neuromotor metadata and 8,460 non-empty DB_fnc files with matching
  metadata. DB_GAN metadata reports a 180 Hz sampling rate in the inspected
  file. Their exact target semantics and generator independence still need
  verification; neither set is used as a real-bot label in the initial run.
- Balabit is human-only for this task: its labels describe account misuse /
  imitated impostors, not web bots. ShenStatic is likewise included only as
  human movement. Optional raw loaders preserve account/user groups for splits.
- The audited ShenStatic tree is `data/shenstatic/shen-static/data`. Its
  existing user-aware loader finds 10,587 usable sessions across 53 users and
  one empty file. MoPE skips and reports empty files, preserves each user as
  a split group, and fails on malformed non-empty files. ShenStatic timestamps
  are interpreted as milliseconds.
- The audited Balabit training tree currently provides 65 sessions across 10
  account groups. Neither human-only source is ever relabeled as bot.

## Statistical choices and caveats

The differential entropy of a Gaussian mixture has no general closed form.
For a bounded, deterministic per-event implementation, MoPE-Net currently
uses the entropy of the moment-matched Gaussian as an approximation. The
typicality residual is `NLL - H_moment`; it is centered and scaled using
held-out human residuals. This is an empirically calibrated standardized
surprise, **not** a mathematically exact mixture typicality score or a
likelihood ratio. A follow-up should compare it against Monte Carlo mixture
entropy and raw NLL on held-out humans and unseen bot families.

The learned increment and leaky accumulator are trained against prefix labels.
They are evidence-like logits, not guaranteed per-event log-likelihood ratios.
Typicality normalization is fitted from held-out validation humans. Temperature
scaling and two-threshold decisions are estimated on a separate calibration
split. A requested 1% false-positive threshold is withheld unless there are at
least 100 human calibration sessions at that prefix; the number of sessions is
always reported.

The model has no session-level summary features and uses only current/past
events. Streaming callers should use `CausalFeatureStream.update()` and pass
its `incoming_target` to `MoPENet.step()` after the initial event. The initial
event has no target. Event timestamps must be strictly increasing.

## Full strength experiment

The headline experiment uses both Phase-1 training groups for moderate and
advanced bots, plus all usable Balabit and ShenStatic records as human-only
data. It runs the human motor-prior stage for 30 epochs and prefix
classification for 40 epochs, with the prior frozen for the first 3 supervised
epochs. Repeat with five seeds and separate output directories. Each seed
creates source/user-safe train, validation, and calibration splits; Phase-1
has no audited participant ID, so only session-level split isolation can be
claimed for that source.

The official Phase-1 test files must remain untouched until all five model
fits are complete. Then evaluate every checkpoint separately on the moderate
and advanced test groups and aggregate the reports with session-bootstrap
intervals:

```powershell
$ErrorActionPreference = 'Stop'
$groups = @('humans_and_moderate_bots', 'humans_and_advanced_bots')
$seeds = 0..4

foreach ($seed in $seeds) {
    $run = "runs\mope_all_humans_seed_$seed"
    python -m mope.train `
        --data_root . `
        --annotation_groups $groups `
        --balabit_human_dir features\Balabit\training_files `
        --shen_human_dir dataset\shenstatic\shen-static\data `
        --out_dir $run `
        --prior_epochs 30 `
        --epochs 40 `
        --freeze_prior_epochs 3 `
        --batch_size 8 `
        --prior_batch_size 32 `
        --eval_batch_size 32 `
        --threads 4 `
        --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}

foreach ($seed in $seeds) {
    $checkpoint = "runs\mope_all_humans_seed_$seed\best_model.pt"
    foreach ($group in $groups) {
        $family = if ($group -eq 'humans_and_moderate_bots') { 'moderate' } else { 'advanced' }
        $output = "results\mope_all_humans\seed_$seed\${family}_test.json"
        python -m mope.evaluate `
            --checkpoint $checkpoint `
            --data_root . `
            --annotation_groups $group `
            --out $output `
            --batch_size 8
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for seed $seed, group $group" }
    }
}

python -m mope.aggregate `
    --report_dir results\mope_all_humans `
    --out results\mope_all_humans\summary.json
if ($LASTEXITCODE -ne 0) { throw 'Aggregation failed' }
```

This is a full CPU-capable schedule, not a quick smoke test. The available
environment has CPU-only PyTorch, and the 10,587-session ShenStatic corpus
makes prior pretraining substantially larger than earlier Phase-1-only runs.
Do not silently reduce epoch counts or cap batches. First validate the data
loader and run a one-epoch smoke test; the smoke score is not a quality result.

Each test report includes 1/2/5/10-second metrics, 10-bin expected calibration
error, per-source/family metrics, calibrated two-threshold operating-point
rates with test human/bot denominators, and time-to-decision/coverage.
`mope.aggregate` summarizes five seeds and bootstraps test sessions.

The Phase-1 official test groups each contain only 15 humans and 15 bots. Even
when the larger calibration set allows a provisional 1% FPR threshold to be
estimated, this small official test does not establish a reliable 1% FPR.
Report the actual test denominators and uncertainty. A cross-family transfer
check (train on one bot annotation group and test on the other) is a separate
experiment, not part of the five-seed headline scores.

## Validation and deferred work

Tests cover future-event perturbation, step/batch equivalence, padding
invariance, split grouping, finite losses, parameter budget, ShenStatic
user-group isolation and empty-file handling, ECE, operating-point denominators,
multi-seed aggregation, and the explicit failure path for unsupported FPR
estimates. Motor-prior pretraining visits every training human once per epoch
with one randomly selected 2/5/10-second crop. Supervised epochs are sized by
the smaller class to prevent a 10k-human corpus from causing thousands of
duplicate bot batches; source/family-balanced human sessions rotate across
epochs, with one random prefix per selected session. The supervised objective
does not train every listed cutoff for every session in each epoch.

The current CPU streaming path does **not** meet the <1 ms/event target:
TorchScript measurements in the development environment were approximately
7-11 ms/event, depending on texture settings and measurement method. Treat
that as a measured limitation, not a latency guarantee; production acceleration
or further simplification is still required. GRL, Group-DRO, family loss,
pseudo-bot exposure, DB_GAN/DB_fnc positives, the Branch B stroke parser, and
training on every cutoff per session remain follow-up work after source-label
mapping and data support are audited.

## DELBOT-Mouse external test

The DELBOT-Mouse archive lists 955 human circle-drawing sessions and 2,596
synthetic bot trajectories from four generator families (GAN, pynput, pyHM,
and NaturalMouseMovement). Use it as a separate synthetic/domain stress test
of already-trained checkpoints, not as training or calibration data for the
primary web-bot experiment. Its task is circle drawing, and the available
manifest does not establish participant identities; therefore its human FPR
is not a deployment-population FPR and its synthetic bot count does not meet
the real-web-bot test target.

The loader checks the manifest against the archive and fails on missing or
unindexed files, unsupported event types, malformed rows, invalid resolution
headers, or non-finite movement values. It includes `Move` and `MoveTouch`
events, applying the repository's existing cleanup for non-increasing or
sub-millisecond timestamps. Coordinates wholly in `[0, 1]` are treated as
viewport-normalized; other coordinates are scaled using the recorded
resolution. Both are converted to a fixed 1536x864 reference frame.

Evaluate every available seed checkpoint against all usable DELBOT sessions:

```powershell
$ErrorActionPreference = 'Stop'
foreach ($seed in 0..3) {
    python -m mope.evaluate_delbot `
        --checkpoint "runs\mope_all_humans_seed_$seed\best_model.pt" `
        --archive "dataset\DELBOT-Mouse\dataset.tar.gz" `
        --out "results\mope_delbot\seed_$seed.json"
    if ($LASTEXITCODE -ne 0) { throw "DELBOT evaluation failed for seed $seed" }
}
python -m mope.aggregate_delbot `
    --report_dir results\mope_delbot `
    --out results\mope_delbot\summary.json `
    --expected_seeds 0 1 2 3
if ($LASTEXITCODE -ne 0) { throw 'DELBOT aggregation failed' }
```

Each 0.5/1/2/5/10-second metric uses only sessions with at least that much
observed trajectory duration. Reports include per-source and per-generator
metrics, exact class denominators, exclusions for short sessions, and whether
the requested minimum of 50 humans and 50 bots is met at each prefix.
Web-domain calibration thresholds are transferred unchanged and explicitly
marked exploratory; no threshold is fit on DELBOT. Use the actual 1-second
eligible cohort as the primary DELBOT score if it meets the 50-per-class
minimum, and interpret longer-prefix scores with their reported denominators.

The archive audit found the following duration-qualified session counts:
0.5 seconds: 923 humans / 1,324 bots; 1 second: 783 / 587; 2 seconds:
381 / 471; 5 seconds: 49 / 338; 10 seconds: 23 / 206. Thus the 50-per-class
minimum is met at 0.5, 1, and 2 seconds, but not at 5 or 10 seconds. Most GAN
trajectories are too short to contribute at 1 second; the report preserves
their counts rather than inventing longer observations.

The current four-checkpoint mean (`results/mope_delbot/summary.json`) is:

| Prefix | Humans / bots | ROC-AUC | PR-AUC | ECE | 50 per class |
|---|---:|---:|---:|---:|---|
| 0.5 s | 923 / 1,324 | 0.268 | 0.490 | 0.568 | yes |
| 1 s | 783 / 587 | 0.427 | 0.436 | 0.412 | yes |
| 2 s | 381 / 471 | 0.408 | 0.495 | 0.532 | yes |
| 5 s | 49 / 338 | 0.656 | 0.912 | 0.791 | no |
| 10 s | 23 / 206 | 0.887 | 0.984 | 0.794 | no |

This is weak cross-domain performance at 0.5–2 seconds: ROC-AUC is below
chance, and the 5/10-second estimates miss the requested human denominator.
At 1 second, the transferred web-calibrated bot threshold produced a mean
observed DELBOT-human FPR of 35.7% across seeds (target in web calibration:
1%); this is a domain-shift diagnostic, not a deployment FPR estimate. The
10-second PR-AUC is strongly affected by the high bot prevalence and only 23
human sessions; it should not be read as a reliable headline score.

## DELBOT human-typicality normalization diagnostic

The standardization buffers `typicality_mean` and `typicality_std` are applied
inside the model before standardized typicality reaches the trained
classifier. Re-estimating them changes classifier inputs, so this is not just
threshold recalibration. The diagnostic below compares the existing
checkpoint as-is against the same checkpoint with those two buffers estimated
from an unlabeled, source-stratified DELBOT human reference subset. It performs
no weight updates and does not use any bot records/labels to estimate the
human statistics.

Human sessions are split by source and session ID with the common
`--split_seed 1701`: half estimate the raw human residual mean/standard
deviation, and the other half are held out for evaluation alongside all
synthetic bots. Participant IDs are unavailable, so the split guarantees
session-disjointness only. The existing per-prefix web temperatures and
thresholds remain fixed for both conditions. This is a transductive,
unsupervised domain-adaptation diagnostic; transferred FPR is exploratory and
not deployment-population performance.

Run all four existing checkpoints and aggregate the paired comparisons:

```powershell
$ErrorActionPreference = 'Stop'
foreach ($seed in 0..3) {
    python -m mope.evaluate_delbot_adaptation `
        --checkpoint "runs\mope_all_humans_seed_$seed\best_model.pt" `
        --archive "dataset\DELBOT-Mouse\dataset.tar.gz" `
        --out "results\mope_delbot_adaptation\adaptation_seed_$seed.json" `
        --split_seed 1701 `
        --reference_fraction 0.5 `
        --batch_size 32 `
        --threads 4
    if ($LASTEXITCODE -ne 0) { throw "Normalization diagnostic failed for seed $seed" }
}
python -m mope.aggregate_delbot_adaptation `
    --report_dir results\mope_delbot_adaptation `
    --out results\mope_delbot_adaptation\summary.json `
    --expected_seeds 0 1 2 3
if ($LASTEXITCODE -ne 0) { throw 'Normalization aggregation failed' }
```

The fixed split has 478 human reference sessions and 477 held-out humans.
Prefix-qualified held-out human/bot counts are 468/1,324 at 0.5 seconds,
404/587 at 1 second, 196/471 at 2 seconds, 26/338 at 5 seconds, and 11/206
at 10 seconds. Only the first three prefixes meet the 50-per-class threshold.
The aggregate reports original and adapted metrics on exactly the same
evaluation sessions, including paired AUC for each bot generator against the
held-out humans. Seed averages are descriptive, not confidence intervals.

The separate curvature-regularity and angular-velocity-variance feature
proposal is deferred. Adding unused inputs cannot change existing checkpoint
predictions; these features require a versioned schema and a separate training
or fine-tuning ablation.

### Current four-seed diagnostic result

The results are saved in `results/mope_delbot_adaptation/summary.json`. The
human-reference residual statistics vary by checkpoint, with original means
from -0.64 to 3.42 and standard deviations from 4.69 to 14.89; the DELBOT
human-reference means range from 8.87 to 16.20 and standard deviations from
46.65 to 74.61 (54,909 event residuals per seed). This is a substantial
domain shift in the raw residual scale.

| Prefix | Held-out humans / bots | Original ROC-AUC | Human-ref ROC-AUC | Delta |
|---|---:|---:|---:|---:|
| 0.5 s | 468 / 1,324 | 0.270 | 0.206 | -0.064 |
| 1 s | 404 / 587 | 0.434 | 0.377 | -0.057 |
| 2 s | 196 / 471 | 0.404 | 0.413 | +0.009 |
| 5 s | 26 / 338 | 0.660 | 0.721 | +0.062 |
| 10 s | 11 / 206 | 0.911 | 0.905 | -0.005 |

At the 1-second transferred web threshold, mean DELBOT-human FPR worsened
from 35.7% to 48.6%, while bot TPR changed from 25.3% to 20.7%. At 2 seconds
FPR remained 59.7% vs. 57.7%. Thus simple target-human recentering/rescaling
does not fix the early-prefix domain failure. A small AUC gain at 2 seconds
and a larger gain at 5 seconds do not support a reliable conclusion at 5
seconds (only 26 held-out humans); at 10 seconds only 11 held-out humans
remain.

Generator-specific comparisons also show mixed effects: at 1 second,
NaturalMouseMovement ROC-AUC changes 0.235 to 0.204, pyHM 0.298 to 0.384
(only 44 pyHM bot sessions), and pynput 0.604 to 0.508. GAN has only 0.5-second
eligible bots (685 sessions), with paired ROC-AUC 0.064 to 0.042. This points
to broader feature/model domain mismatch rather than a single global
typicality-statistics fix. These remain synthetic circle-task diagnostics,
not deployment claims.

## LightGBM kinematic baseline

The attached [model/gbm_model.py](../model/gbm_model.py) is now hardened and
used by a reproducible Phase-1 training and evaluation path. It validates
trajectory shapes, finite values and strictly increasing timestamps; requires
full observed duration before counting a prefix; includes prefix duration as a
feature; validates labels/schema instead of silently omitting columns; and
persists the selected feature schema with model metadata. Monotonic
constraints are disabled by default because their directions are hypotheses,
not established across these domains. Prefix rows are weighted so each
session contributes equally within its class.

Training splits Phase-1 train sessions before making prefix rows, stratifies
by class and bot family, and never opens official Phase-1 test annotations.
The evaluator reports official Phase-1 test and DELBOT as separate targets;
DELBOT circle-task scores must not be interpreted as deployment metrics.

Install the GBM-specific packages into the same virtual environment used to
run the commands below:

```powershell
python -m pip install -r requirements-gbm.txt
```

Run one seeded training and both tests from the repository root:

```powershell
$ErrorActionPreference = 'Stop'
python files\train_gbm.py `
    --data_root . `
    --annotation_groups humans_and_moderate_bots humans_and_advanced_bots `
    --out_dir runs\gbm_phase1_seed_0 `
    --validation_fraction 0.2 `
    --num_boost_round 600 `
    --seed 0
if ($LASTEXITCODE -ne 0) { throw 'GBM training failed' }

python files\evaluate_gbm.py `
    --model_dir runs\gbm_phase1_seed_0 `
    --target phase1 `
    --data_root . `
    --annotation_groups humans_and_moderate_bots humans_and_advanced_bots `
    --out results\gbm_phase1\phase1_test.json
if ($LASTEXITCODE -ne 0) { throw 'GBM Phase-1 evaluation failed' }

python files\evaluate_gbm.py `
    --model_dir runs\gbm_phase1_seed_0 `
    --target delbot `
    --archive dataset\DELBOT-Mouse\dataset.tar.gz `
    --out results\gbm_delbot\delbot_test.json
if ($LASTEXITCODE -ne 0) { throw 'GBM DELBOT evaluation failed' }
```

### Initial GBM run

The command above was run with the current project data and environment.
The deduplicated Phase-1 training corpus had 105 sessions: 35 human, 35
moderate bot, and 35 advanced bot. The session-level split used 84 sessions
for training (28 from each group) and 21 for validation (7 from each group).
The saved best iteration was 2; validation metrics are based on only 21
sessions and are not a reliable estimate of generalization.

On the official Phase-1 test, 45 unique sessions were evaluated (15 human,
15 moderate bot, and 15 advanced bot; shared humans are deduplicated). ROC-AUC
was 1.00 at every prefix, with balanced accuracy 0.967 at 2/5 seconds and
0.933 at 10 seconds. This is encouraging within Phase-1 but still a small
holdout and does not establish a 1% FPR.

On DELBOT, performance was poor: ROC-AUC was 0.267 at 0.5 seconds, 0.368 at
1 second, and 0.321 at 2 seconds. At the fixed 0.5 probability threshold,
1-second human FPR was 59.3% and bot TPR 22.4%. This indicates severe
cross-domain/task shift; the Phase-1-trained GBM does not outperform the
previous MoPE cross-domain result on these early prefixes. Results are saved
separately in `results/gbm_phase1/phase1_test.json` and
`results/gbm_delbot/delbot_test.json`.

### MIM-Net comparison on the exact GBM DELBOT cohort

The MIM-Net evaluator takes the existing GBM DELBOT report as input and scores
the exact same `(session_id, prefix_seconds)` rows. It truncates each movement
stream before computing MIM-Net features and recomputes auxiliary features
from that prefix, rather than allowing full-session values to leak into early
prefix predictions:

```powershell
python files\evaluate_mimnet_delbot.py `
    --checkpoint runs\mimnet_moderate_bots\best_model.pt `
    --gbm_report results\gbm_delbot\delbot_test.json `
    --archive dataset\DELBOT-Mouse\dataset.tar.gz `
    --out results\mimnet_delbot\gbm_matched.json `
    --batch_size 32 `
    --threads 4
if ($LASTEXITCODE -ne 0) { throw 'MIM-Net DELBOT evaluation failed' }
```

The report verifies that all 5,081 session-prefix keys match the GBM report.
With `runs/mimnet_moderate_bots/best_model.pt`, MIM-Net ROC-AUC was 0.531,
0.776, and 0.742 at 0.5, 1, and 2 seconds, compared with GBM's 0.267, 0.368,
and 0.321 on those same sessions. At 1 second, fixed-0.5 MIM-Net FPR/TPR were
43.3%/75.9%, compared with GBM's 59.3%/22.4%. The 5/10-second cohorts have
fewer than 50 human sessions and are not reliable operating-point estimates.

This is a same-test-cohort comparison, not a fully matched training
experiment: the selected MIM-Net checkpoint was trained on Phase-1 humans and
moderate bots only, while this GBM checkpoint was trained on both moderate
and advanced Phase-1 bots. DELBOT is also a synthetic circle-task domain, not
a deployment-population FPR estimate. The full aligned predictions and
metrics are in `results/mimnet_delbot/gbm_matched.json`.

The current data are small for robust GBM model selection. For a stronger
study, repeat training across several seeds and report all runs; do not choose
features or thresholds by repeatedly checking the official test. Any
DELBOT-trained experiment should use a session-disjoint holdout and keep that
circle-task result separate from the Phase-1-trained cross-domain test.
