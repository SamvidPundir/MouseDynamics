import io
import json
import tarfile
import warnings

import numpy as np
import torch

from mope.aggregate import aggregate_reports
from mope.aggregate_delbot import aggregate_reports as aggregate_delbot_reports
from mope.aggregate_delbot_adaptation import (
    aggregate_reports as aggregate_delbot_adaptation_reports,
)
from mope.calibration import binary_metrics, select_two_thresholds
from mope.data import (
    PrefixDataset,
    SessionBalancedPrefixSampler,
    TrajectoryRecord,
    load_delbot_records,
    load_shen_human_records,
    split_records,
)
from mope.evaluate import _decision_summary
from mope.evaluate import _operating_point_metrics
from mope.evaluate_delbot import _detection_rates_by_group
from mope.evaluate_delbot_adaptation import (
    estimate_human_typicality_statistics,
    split_human_reference,
)
from mope.features import CausalFeatureStream, build_causal_trajectory
from mope.losses import human_prior_loss, prefix_classification_loss
from mope.model import MoPENet


def _trajectory(session_id: str, offset: float = 0.0, count: int = 12):
    time = np.arange(count, dtype=np.float64) * 16.0
    x = offset + np.cumsum(np.sin(np.arange(count) / 2.0) * 2.0 + 1.0)
    y = np.cumsum(np.cos(np.arange(count) / 3.0) * 1.5)
    return build_causal_trajectory(session_id, x, y, time)


def _batch(trajectories):
    length = max(len(item.features) for item in trajectories)
    features = torch.zeros(len(trajectories), length, 9)
    targets = torch.zeros(len(trajectories), length, 3)
    elapsed = torch.zeros(len(trajectories), length)
    target_mask = torch.zeros(len(trajectories), length, dtype=torch.bool)
    padding = torch.ones(len(trajectories), length, dtype=torch.bool)
    for row, item in enumerate(trajectories):
        size = len(item.features)
        features[row, :size] = torch.from_numpy(item.features)
        targets[row, :size] = torch.from_numpy(item.incoming_targets)
        elapsed[row, :size] = torch.from_numpy(item.elapsed_seconds)
        target_mask[row, :size] = torch.from_numpy(item.target_mask)
        padding[row, :size] = False
    return features, targets, elapsed, padding, target_mask


def test_causal_features_ignore_future_events():
    x = np.arange(12, dtype=np.float64)
    y = np.arange(12, dtype=np.float64) ** 2
    times = np.arange(12, dtype=np.float64) * 20.0
    original = build_causal_trajectory("original", x, y, times)
    changed = x.copy()
    changed[8:] += 1000.0
    perturbed = build_causal_trajectory("perturbed", changed, y, times)
    np.testing.assert_array_equal(original.features[:8], perturbed.features[:8])
    np.testing.assert_array_equal(
        original.incoming_targets[:8], perturbed.incoming_targets[:8]
    )
    np.testing.assert_array_equal(original.elapsed_seconds[:8], perturbed.elapsed_seconds[:8])


def test_vectorized_features_match_incremental_feature_stream():
    trajectory = _trajectory("stream-equivalence", count=24)
    stream = CausalFeatureStream()
    observations = [
        stream.update(x, y, timestamp)
        for x, y, timestamp in zip(
            np.cumsum(np.sin(np.arange(24) / 2.0) * 2.0 + 1.0),
            np.cumsum(np.cos(np.arange(24) / 3.0) * 1.5),
            np.arange(24) * 16.0,
        )
    ]
    np.testing.assert_allclose(
        trajectory.features,
        np.stack([observation.features for observation in observations]),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        trajectory.incoming_targets[1:],
        np.stack([observation.incoming_target for observation in observations[1:]]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_streaming_step_matches_batched_forward():
    torch.manual_seed(4)
    trajectory = _trajectory("stream", count=19)
    features, targets, elapsed, padding, target_mask = _batch([trajectory])
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8).eval()
    with torch.no_grad():
        batched = model(features, targets, elapsed, padding, target_mask)
        state = model.init_state(1)
        output_names = (
            "logits",
            "evidence",
            "nll",
            "entropy",
            "typicality",
            "raw_typicality",
        )
        step_outputs = {name: [] for name in output_names}
        for index in range(features.shape[1]):
            output, state = model.step(
                features[:, index],
                elapsed[:, index],
                state,
                incoming_target=targets[:, index],
                target_valid=target_mask[:, index],
                valid=~padding[:, index],
            )
            for name in output_names:
                step_outputs[name].append(output[name])
    for name, outputs in step_outputs.items():
        torch.testing.assert_close(
            batched[name], torch.stack(outputs, dim=1), rtol=0.0, atol=1e-5
        )


def test_model_outputs_ignore_future_events():
    torch.manual_seed(12)
    trajectory = _trajectory("causal-model", count=19)
    features, targets, elapsed, padding, target_mask = _batch([trajectory])
    changed_features = features.clone()
    changed_targets = targets.clone()
    cutoff = 8
    changed_features[:, cutoff + 1 :] += 100.0
    changed_targets[:, cutoff + 1 :] -= 50.0
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8).eval()
    with torch.no_grad():
        original = model(features, targets, elapsed, padding, target_mask)
        perturbed = model(
            changed_features, changed_targets, elapsed, padding, target_mask
        )
    for name in ("logits", "evidence", "nll", "typicality"):
        torch.testing.assert_close(
            original[name][:, : cutoff + 1],
            perturbed[name][:, : cutoff + 1],
            rtol=0.0,
            atol=1e-6,
        )


def test_padding_does_not_change_valid_prefix_outputs():
    torch.manual_seed(7)
    short = _trajectory("short", count=7)
    long = _trajectory("long", count=15, offset=20.0)
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8).eval()
    short_batch = _batch([short])
    combined_batch = _batch([short, long])
    with torch.no_grad():
        alone = model(*short_batch[:3], short_batch[3], short_batch[4])["logits"]
        combined = model(
            *combined_batch[:3],
            combined_batch[3],
            combined_batch[4],
        )["logits"]
    torch.testing.assert_close(
        alone[0], combined[0, : len(short.features)], rtol=0.0, atol=1e-6
    )


def test_losses_are_finite_and_backpropagate():
    torch.manual_seed(9)
    trajectories = [_trajectory("human", count=12), _trajectory("bot", offset=4.0, count=10)]
    features, targets, elapsed, padding, target_mask = _batch(trajectories)
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8)
    outputs = model(features, targets, elapsed, padding, target_mask)
    prior_loss = human_prior_loss(outputs, target_mask & ~padding)
    class_loss = prefix_classification_loss(
        outputs,
        torch.tensor([0.0, 1.0]),
        padding,
        torch.tensor([2.0, 5.0]),
    )
    loss = prior_loss + class_loss
    assert torch.isfinite(loss)
    loss.backward()
    assert model.mixture_head.weight.grad is not None
    assert torch.isfinite(model.mixture_head.weight.grad).all()


def test_default_model_fits_parameter_budget():
    model = MoPENet()
    assert model.parameter_count() < 250_000


def test_group_split_keeps_user_groups_disjoint():
    records = []
    for label in (0, 1):
        for group in range(10):
            records.append(
                TrajectoryRecord(
                    _trajectory(f"{label}-{group}"),
                    label,
                    "test-source",
                    "human" if label == 0 else "bot-family",
                    f"user-{label}-{group}",
                )
            )
    train, validation, calibration = split_records(records, seed=3)
    group_sets = [
        {record.group_id for record in partition}
        for partition in (train, validation, calibration)
    ]
    assert not (group_sets[0] & group_sets[1])
    assert not (group_sets[0] & group_sets[2])
    assert not (group_sets[1] & group_sets[2])


def _write_delbot_archive(tmp_path, manifest, entries):
    root = tmp_path / "delbot"
    root.mkdir()
    (root / "sessions.json").write_text(json.dumps(manifest), encoding="utf-8")
    archive_path = root / "dataset.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, contents in entries.items():
            payload = contents.encode("utf-8")
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    return archive_path


def test_delbot_loader_uses_manifest_sources_and_canonical_coordinates(tmp_path):
    human_path = "circles_human_pc1/human.txt"
    bot_path = "circles_bot_gan/bot.txt"
    archive_path = _write_delbot_archive(
        tmp_path,
        {
            "human": [f"../../python/{human_path}"],
            "bot": [f"../../python/{bot_path}"],
        },
        {
            human_path: (
                "resolution:1000,500\n"
                "0,Pressed,0.1,0.5\n"
                "10,MoveTouch,0.1,0.5\n"
                "26,MoveTouch,0.2,0.5\n"
                "42,MoveTouch,0.3,0.5"
            ),
            bot_path: (
                "resolution:1536,864\n"
                "0,Pressed,100,100\n"
                "10,Move,100,100\n"
                "26,Move,120,100\n"
                "42,Move,140,100"
            ),
        },
    )

    records = load_delbot_records(archive_path)
    by_label = {record.label: record for record in records}
    human, bot = by_label[0], by_label[1]

    assert human.session_id == f"delbot/{human_path}"
    assert (human.label, human.family, human.source) == (
        0,
        "human",
        "delbot:circles_human_pc1",
    )
    assert (bot.label, bot.family, bot.source) == (
        1,
        "gan",
        "delbot:circles_bot_gan",
    )
    np.testing.assert_allclose(human.trajectory.incoming_targets[1, 0], 7.68)
    np.testing.assert_allclose(bot.trajectory.incoming_targets[1, 0], 1.0)


def test_delbot_loader_fails_when_manifest_entry_is_missing(tmp_path):
    archive_path = _write_delbot_archive(
        tmp_path,
        {
            "human": ["../../python/circles_human_pc1/missing.txt"],
            "bot": [],
        },
        {},
    )

    try:
        load_delbot_records(archive_path)
    except ValueError as error:
        assert "missing archive file" in str(error)
    else:
        raise AssertionError("Manifest/archive mismatch must fail")


def test_delbot_generator_detection_rates_use_transferred_threshold():
    rows = [
        {
            "family": "gan",
            "prefix_seconds": 1.0,
            "label": 1,
            "p_bot": 0.8,
            "calibrated_logit": 1.4,
        },
        {
            "family": "gan",
            "prefix_seconds": 1.0,
            "label": 1,
            "p_bot": 0.3,
            "calibrated_logit": -0.8,
        },
    ]

    rates = _detection_rates_by_group(rows, {"1.0": {"tau_bot": 1.0}}, "family")

    assert rates["gan"]["1.0"]["bot_tpr_at_0_5"] == 0.5
    assert rates["gan"]["1.0"]["bot_tpr_at_transferred_web_tau_bot"] == 0.5
    assert rates["gan"]["1.0"]["human_fpr_at_transferred_web_tau_bot"] is None


def test_delbot_seed_aggregate_keeps_denominators_and_averages_metrics():
    metric = {
        "sessions": 100,
        "humans": 60,
        "bots": 40,
        "roc_auc": 0.5,
        "pr_auc": 0.6,
        "expected_calibration_error_10_bins": 0.1,
        "accuracy_at_0_5": 0.6,
        "balanced_accuracy_at_0_5": 0.55,
        "tpr_at_0_5": 0.7,
        "fpr_at_0_5": 0.2,
    }

    def report(seed, roc_auc):
        prefix_metrics = {**metric, "roc_auc": roc_auc}
        return {
            "seed": seed,
            "sessions": 100,
            "human_sessions": 60,
            "synthetic_bot_sessions": 40,
            "minimum_sample_requirement_per_class": 50,
            "prefix_coverage": {
                "1.0": {
                    "human_sessions": 60,
                    "bot_sessions": 40,
                    "minimum_50_per_class_met": False,
                }
            },
            "prefix_metrics": {"1.0": prefix_metrics},
            "source_metrics": {},
            "family_metrics": {},
            "transferred_web_calibration_operating_points": {
                "1.0": {
                    "human_sessions": 60,
                    "bot_sessions": 40,
                    "tau_bot_calibrated_logit": -1.0,
                    "tau_human_calibrated_logit": 1.0,
                    "bot_tpr_at_tau_bot": roc_auc,
                    "human_fpr_at_tau_bot": roc_auc / 2,
                    "human_tnr_at_tau_human": 0.9,
                    "bot_fnr_at_tau_human": 0.1,
                }
            },
            "source_detection_rates": {},
            "family_detection_rates": {},
        }

    aggregate = aggregate_delbot_reports(
        [report(1, 0.4), report(0, 0.6)],
        expected_seeds=[0, 1],
    )

    result = aggregate["prefix_metrics"]["1.0"]
    assert aggregate["seeds"] == [0, 1]
    assert result["sessions"] == 100
    assert result["mean_across_seeds"]["roc_auc"] == 0.5
    assert result["per_seed"]["0"]["roc_auc"] == 0.6
    operating = aggregate["transferred_web_calibration_operating_points"]["1.0"]
    assert operating["human_sessions"] == 60
    assert operating["mean_across_seeds"]["human_fpr_at_tau_bot"] == 0.25


def test_delbot_human_reference_split_is_source_stratified_and_disjoint():
    records = [
        TrajectoryRecord(
            _trajectory(f"{source}-{index}"),
            0,
            source,
            "human",
            f"{source}-{index}",
        )
        for source in ("delbot:pc1", "delbot:pc2", "delbot:vm")
        for index in range(6)
    ]

    reference, heldout = split_human_reference(records, seed=17)

    reference_ids = {record.session_id for record in reference}
    heldout_ids = {record.session_id for record in heldout}
    assert not reference_ids & heldout_ids
    assert reference_ids | heldout_ids == {
        record.session_id for record in records
    }
    assert len(reference) == len(heldout) == 9
    for source in ("delbot:pc1", "delbot:pc2", "delbot:vm"):
        assert sum(record.source == source for record in reference) == 3
        assert sum(record.source == source for record in heldout) == 3
    repeat_reference, repeat_heldout = split_human_reference(records, seed=17)
    assert [record.session_id for record in reference] == [
        record.session_id for record in repeat_reference
    ]
    assert [record.session_id for record in heldout] == [
        record.session_id for record in repeat_heldout
    ]


def test_delbot_typicality_statistics_reject_bot_reference_records():
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8)
    bot = TrajectoryRecord(
        _trajectory("bot-reference"),
        1,
        "delbot:circles_bot_gan",
        "gan",
        "bot-reference",
    )

    try:
        estimate_human_typicality_statistics(
            model,
            [bot],
            torch.device("cpu"),
            batch_size=1,
        )
    except ValueError as error:
        assert "human records only" in str(error)
    else:
        raise AssertionError("Bot sessions must not estimate human normalization")


def test_delbot_typicality_statistics_fit_only_human_reference_events():
    torch.manual_seed(29)
    model = MoPENet(hidden_size=16, mixture_components=3, texture_channels=8)
    humans = [
        TrajectoryRecord(
            _trajectory(f"human-{index}", offset=float(index)),
            0,
            "delbot:human-source",
            "human",
            f"human-{index}",
        )
        for index in range(3)
    ]

    mean, standard_deviation, residual_count = estimate_human_typicality_statistics(
        model,
        humans,
        torch.device("cpu"),
        batch_size=2,
    )

    assert residual_count == sum(
        int(record.trajectory.target_mask.sum()) for record in humans
    )
    assert np.isfinite(mean)
    assert np.isfinite(standard_deviation) and standard_deviation >= 1e-4
    assert mean == float(model.typicality_mean)
    assert standard_deviation == float(model.typicality_std)


def test_delbot_adaptation_aggregate_requires_identical_split():
    metric = {
        "sessions": 2,
        "humans": 1,
        "bots": 1,
        "roc_auc": 0.5,
        "pr_auc": 0.5,
        "expected_calibration_error_10_bins": 0.2,
        "accuracy_at_0_5": 0.5,
        "balanced_accuracy_at_0_5": 0.5,
        "tpr_at_0_5": 1.0,
        "fpr_at_0_5": 1.0,
    }

    def report(seed, fingerprint):
        condition = {
            "prefix_counts": {
                "0.5": {
                    "heldout_human_sessions": 1,
                    "synthetic_bot_sessions": 1,
                    "minimum_50_per_class_met": False,
                }
            },
            "prefix_metrics": {"0.5": metric},
            "bot_family_vs_heldout_humans": {
                "gan": {"0.5": metric}
            },
            "transferred_web_thresholds": {},
        }
        return {
            "seed": seed,
            "split": {
                "seed": 17,
                "reference_human_session_id_sha256": fingerprint,
            },
            "evaluation_sessions": {"heldout_humans": 1, "synthetic_bots": 1},
            "fixed_web_calibration": {},
            "typicality_statistics": {},
            "original_normalization": condition,
            "delbot_human_reference_normalization": condition,
        }

    aggregate = aggregate_delbot_adaptation_reports(
        [report(0, "same"), report(1, "same")],
        expected_seeds=[0, 1],
    )
    assert aggregate["overall_prefix_metrics"]["0.5"]["adapted_minus_original"][
        "roc_auc"
    ] == 0.0
    assert aggregate["bot_family_vs_heldout_humans"]["gan"]["0.5"][
        "original_mean_across_seeds"
    ]["roc_auc"] == 0.5

    try:
        aggregate_delbot_adaptation_reports(
            [report(0, "same"), report(1, "different")],
            expected_seeds=[0, 1],
        )
    except ValueError as error:
        assert "identical split" in str(error)
    else:
        raise AssertionError("Reports on different human splits must not aggregate")


def test_shenstatic_loader_preserves_users_and_reports_empty_sessions(tmp_path):
    data_root = tmp_path / "shenstatic" / "shen-static" / "data"
    first_user = data_root / "user_a"
    second_user = data_root / "user_b"
    first_user.mkdir(parents=True)
    second_user.mkdir(parents=True)
    (first_user / "valid.txt").write_text(
        "512 0 0 1000 Mouse\n"
        "512 1 1 1016 Mouse\n"
        "512 2 1 1032 Mouse\n"
        "512 3 2 1048 Mouse\n",
        encoding="utf-8",
    )
    (second_user / "valid.txt").write_text(
        "512 4 0 2000 Mouse\n"
        "512 5 1 2016 Mouse\n"
        "512 6 1 2032 Mouse\n"
        "512 7 2 2048 Mouse\n",
        encoding="utf-8",
    )
    (second_user / "empty.txt").write_text("", encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = load_shen_human_records(tmp_path / "shenstatic")

    assert len(records) == 2
    assert {record.group_id for record in records} == {"shen:user_a", "shen:user_b"}
    assert len(caught) == 1
    assert "Skipped 1 empty ShenStatic session file" in str(caught[0].message)


def test_shenstatic_loader_fails_on_malformed_nonempty_sessions(tmp_path):
    user_dir = tmp_path / "data" / "user_a"
    user_dir.mkdir(parents=True)
    (user_dir / "broken.txt").write_text("not a mouse event\n", encoding="utf-8")

    try:
        load_shen_human_records(tmp_path / "data")
    except ValueError as error:
        assert "invalid ShenStatic event" in str(error)
    else:
        raise AssertionError("Malformed non-empty ShenStatic file must fail loudly")


def test_balanced_epoch_visits_each_session_at_least_once():
    records = [
        TrajectoryRecord(
            _trajectory(f"{label}-{group}"),
            label,
            "source",
            "human" if label == 0 else "bot",
            f"user-{label}-{group}",
        )
        for label in (0, 1)
        for group in range(10)
    ]
    dataset = PrefixDataset(records)
    sampler = SessionBalancedPrefixSampler(dataset, batch_size=4, seed=3)
    sampled_sessions = {
        dataset.items[item_index][0]
        for batch in sampler
        for item_index in batch
    }

    assert sampled_sessions == set(range(len(records)))


def test_balanced_sampler_epoch_length_tracks_smaller_class():
    records = [
        TrajectoryRecord(
            _trajectory(f"{label}-{group}"),
            label,
            "source",
            "human" if label == 0 else "bot",
            f"user-{label}-{group}",
        )
        for label, count in ((0, 10), (1, 6))
        for group in range(count)
    ]
    dataset = PrefixDataset(records)
    sampler = SessionBalancedPrefixSampler(dataset, batch_size=4, seed=3)
    batches = list(sampler)

    assert len(batches) == 3
    for batch in batches:
        labels = [records[dataset.items[index][0]].label for index in batch]
        assert labels.count(0) == labels.count(1) == 2


def test_one_percent_fpr_is_not_claimed_with_tiny_calibration_set():
    thresholds = select_two_thresholds(
        np.linspace(0.1, 0.9, 15),
        np.linspace(0.2, 0.95, 15),
        target_false_positive_rate=0.01,
    )
    assert thresholds["tau_bot"] is None
    assert thresholds["human_calibration_sessions"] == 15
    assert thresholds["bot_threshold_status"].startswith("insufficient_human")


def test_binary_metrics_include_ece_and_validate_probabilities():
    metrics = binary_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
    )

    assert 0.0 <= metrics["expected_calibration_error_10_bins"] <= 1.0
    try:
        binary_metrics(np.asarray([0, 1]), np.asarray([0.2, 1.2]))
    except ValueError as error:
        assert "finite values in [0, 1]" in str(error)
    else:
        raise AssertionError("Invalid probabilities must fail")


def test_operating_point_reports_test_denominators_and_unavailable_fpr():
    rows = [
        {"prefix_seconds": 1.0, "label": 0, "calibrated_logit": -0.5},
        {"prefix_seconds": 1.0, "label": 1, "calibrated_logit": 0.7},
    ]

    result = _operating_point_metrics(
        rows,
        {"1.0": {"tau_bot": None, "tau_human": -1.0}},
    )

    assert result["1.0"]["human_sessions"] == 1
    assert result["1.0"]["bot_sessions"] == 1
    assert result["1.0"]["human_fpr_at_tau_bot"] is None
    assert result["1.0"]["bot_tpr_at_tau_bot"] is None


def test_aggregate_reports_bootstraps_sessions_and_averages_seeds():
    predictions = [
        {
            "session_id": f"session-{index}",
            "prefix_seconds": 1.0,
            "label": int(index >= 3),
            "p_bot": probability,
        }
        for index, probability in enumerate((0.1, 0.2, 0.3, 0.7, 0.8, 0.9))
    ]
    reports = [
        {
            "seed": seed,
            "annotation_groups": ["moderate"],
            "predictions": predictions,
            "operating_point_metrics": {
                "1.0": {
                    "bot_tpr_at_tau_bot": 0.8,
                    "human_fpr_at_tau_bot": 0.1,
                    "human_tnr_at_tau_human": 0.7,
                    "bot_fnr_at_tau_human": 0.2,
                }
            },
            "family_metrics": {
                "human": {"1.0": {"sessions": 3, "roc_auc": 1.0, "pr_auc": 1.0,
                                  "expected_calibration_error_10_bins": 0.1,
                                  "balanced_accuracy_at_0_5": 1.0}}
            },
            "source_metrics": {},
            "time_to_decision": {
                "decision_coverage": 0.5 + seed * 0.1,
                "median_time_to_decision_seconds": 2.0,
                "p90_time_to_decision_seconds": 5.0,
            },
        }
        for seed in range(3)
    ]

    aggregate = aggregate_reports(
        reports,
        bootstrap_samples=50,
        seed=2,
        expected_seed_count=3,
    )
    result = aggregate["families"]["moderate"]["prefix_metrics"]["1.0"]

    assert result["sessions"] == 6
    assert result["humans"] == 3
    assert result["bots"] == 3
    assert result["mean_across_seeds"]["roc_auc"] == 1.0
    assert result[
        "session_bootstrap_95_percentile_ci_for_seed_mean"
    ]["roc_auc"] is not None
    assert np.isclose(
        result["operating_point_mean_across_seeds"]["human_fpr_at_tau_bot"],
        0.1,
    )
    assert aggregate["families"]["moderate"]["subgroup_metrics"][
        "family_metrics"
    ]["human"]["1.0"]["sessions"] == 3
    try:
        aggregate_reports(reports[:2], expected_seed_count=3)
    except ValueError as error:
        assert "expected 3 seed reports, found 2" in str(error)
    else:
        raise AssertionError("Incomplete seed ensembles must fail")
    assert np.isclose(
        aggregate["families"]["moderate"]["time_to_decision"][
            "decision_coverage"
        ]["mean_across_seeds"],
        0.6,
    )


def test_time_to_decision_uses_calibrated_logit_thresholds():
    rows = [
        {
            "session_id": "early-bot",
            "label": 1,
            "prefix_seconds": 0.5,
            "calibrated_logit": 1.2,
            "p_bot": 0.77,
        }
    ]
    thresholds = {
        "0.5": {
            "tau_bot": 1.0,
            "tau_human": -1.0,
        }
    }

    summary = _decision_summary(rows, thresholds)

    assert summary["decided_sessions"] == 1
    assert summary["per_session"][0]["decision"] == {"label": 1, "seconds": 0.5}


def test_stream_rejects_non_increasing_timestamps():
    try:
        build_causal_trajectory(
            "bad-time",
            np.asarray([0.0, 1.0]),
            np.asarray([0.0, 1.0]),
            np.asarray([10.0, 10.0]),
        )
    except ValueError as error:
        assert "strictly increasing" in str(error)
    else:
        raise AssertionError("Non-increasing timestamps should be rejected")
