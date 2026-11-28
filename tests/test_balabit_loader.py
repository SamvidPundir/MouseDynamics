import json
import sys

import numpy as np
import pytest

from dataset.balabit_loader import load_balabit_session_file, load_balabit_sessions
from dataset.shenstatic_loader import (
    load_shen_session_file,
    load_shen_sessions,
    split_shen_sessions_by_user,
)
from scripts.evaluate_balabit_human_only import main as anomaly_evaluation_main
from scripts.train import session_level_split
from scripts.train_mimnet import SessionBalancedBatchSampler, split_proxy_positive_sessions


def test_balabit_reader_converts_seconds_and_drops_duplicate_times(tmp_path):
    user_dir = tmp_path / "user12"
    user_dir.mkdir()
    session_file = user_dir / "session_123"
    session_file.write_text(
        "record timestamp,client timestamp,button,state,x,y\n"
        "0.0,0.0,NoButton,Move,0,0\n"
        "0.1,0.1,NoButton,Move,10,5\n"
        "0.1,0.1,Left,Pressed,10,5\n"
        "0.2,0.2,NoButton,Move,20,10\n"
        "0.3,0.3,NoButton,Move,30,5\n"
        "0.4,0.4,NoButton,Move,40,0\n",
        encoding="utf-8",
    )

    session = load_balabit_session_file(session_file)

    assert session.session_id == "balabit/user12/session_123"
    assert session.label == 0
    assert session.features.shape == (3, 12)
    assert np.allclose(session.dt_raw, [0.1, 0.1, 0.1])
    assert np.isfinite(session.features).all()


def test_balabit_loader_finds_extensionless_sessions_recursively(tmp_path):
    user_dir = tmp_path / "user12"
    user_dir.mkdir()
    session_file = user_dir / "session_123"
    session_file.write_text(
        "record timestamp,x,y\n"
        "0.0,0,0\n"
        "0.1,1,1\n"
        "0.2,2,1\n"
        "0.3,3,0\n",
        encoding="utf-8",
    )

    sessions = load_balabit_sessions(tmp_path)

    assert len(sessions) == 1
    assert sessions[0].session_id == "balabit/user12/session_123"


def test_balabit_reader_rejects_missing_required_columns(tmp_path):
    session_file = tmp_path / "session_123"
    session_file.write_text("timestamp,x,y\n0,0,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required Balabit columns"):
        load_balabit_session_file(session_file)


def test_session_split_keeps_balabit_accounts_together():
    sessions = [
        type("Session", (), {"session_id": f"balabit/user{user}/session_{index}", "label": 0})()
        for user in range(5)
        for index in range(2)
    ] + [
        type("Session", (), {"session_id": f"dbgan_{index}", "label": 1})()
        for index in range(10)
    ]

    train, validation = session_level_split(sessions, val_frac=0.2, seed=7)

    train_users = {
        session.session_id.split("/")[1]
        for session in train if session.session_id.startswith("balabit/")
    }
    validation_users = {
        session.session_id.split("/")[1]
        for session in validation if session.session_id.startswith("balabit/")
    }
    assert train_users.isdisjoint(validation_users)
    assert train_users | validation_users == {f"user{user}" for user in range(5)}
    assert {session.label for session in train} == {0, 1}
    assert {session.label for session in validation} == {0, 1}


def test_session_balanced_sampler_honors_batch_cap():
    class DummySession:
        def __init__(self, label):
            self.label = label

    class DummyDataset:
        sessions = [DummySession(0), DummySession(0), DummySession(1), DummySession(1)]
        items = [(session_index, window) for session_index in range(4) for window in range(20)]

        def __len__(self):
            return len(self.items)

    sampler = SessionBalancedBatchSampler(DummyDataset(), batch_size=4, seed=3, max_batches=2)

    batches = list(sampler)
    assert len(batches) == 2
    assert all(len(batch) == 4 for batch in batches)


def test_proxy_positive_holdout_is_disjoint_and_reproducible():
    sessions = [type("Session", (), {"session_id": f"dbgan_{index}"})() for index in range(10)]

    training, held_out = split_proxy_positive_sessions(sessions, test_fraction=0.2, seed=11)
    training_again, held_out_again = split_proxy_positive_sessions(sessions, test_fraction=0.2, seed=11)

    training_ids = {session.session_id for session in training}
    held_out_ids = {session.session_id for session in held_out}
    assert training_ids.isdisjoint(held_out_ids)
    assert training_ids | held_out_ids == {session.session_id for session in sessions}
    assert held_out_ids == {session.session_id for session in held_out_again}
    assert training_ids == {session.session_id for session in training_again}


def test_human_only_anomaly_cli_ignores_challenge_labels(tmp_path, monkeypatch):
    train_dir = tmp_path / "balabit_train"
    test_dir = tmp_path / "balabit_test"
    dbgan = tmp_path / "dbgan"
    (dbgan / "raw").mkdir(parents=True)
    (dbgan / "neuromotor").mkdir()

    def write_session(directory, user, count=32):
        user_dir = directory / f"user{user}"
        user_dir.mkdir(parents=True)
        rows = ["record timestamp,client timestamp,button,state,x,y"]
        rows.extend(
            f"{index * 0.02},{index * 0.02},NoButton,Move,{index},{index % 7}"
            for index in range(count)
        )
        (user_dir / f"session_{user}").write_text("\n".join(rows), encoding="utf-8")

    for user in range(4):
        write_session(train_dir, user)
    write_session(test_dir, 10)
    for index in range(4):
        points = np.column_stack([np.arange(32), np.sin(np.arange(32) + index)])
        np.savetxt(dbgan / "raw" / f"synthetic_{index}.txt", points)

    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_balabit_human_only.py",
            "--balabit_train_dir", str(train_dir),
            "--balabit_test_dir", str(test_dir),
            "--synthetic_bot_dir", str(dbgan),
            "--out", str(output),
        ],
    )
    anomaly_evaluation_main()

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["balabit_split"]["challenge_labels_used"] is False
    assert report["domains"]["balabit_test_human_only"]["sessions"] == 1
    assert report["domains"]["balabit_human_vs_dbgan_synthetic_proxy"]["sessions"] == 5


def test_shenstatic_loader_uses_xy_and_timestamp_with_trailing_event(tmp_path):
    user_dir = tmp_path / "user_a"
    raw_dir = user_dir / "RawData"
    raw_dir.mkdir(parents=True)
    session_file = raw_dir / "session.txt"
    session_file.write_text(
        "512 10 20 1000 MouseCertifi\n"
        "512 11 22 1016 MouseCertifi\n"
        "512 12 23 1032 MouseCertifi\n"
        "512 14 25 1048 MouseCertifi\n"
        "512 16 28 1064 MouseCertifi\n",
        encoding="utf-8",
    )

    session = load_shen_session_file(session_file)
    sessions = load_shen_sessions(tmp_path)

    assert session.features.shape == (3, 12)
    assert np.allclose(session.dt_raw, [0.016, 0.016, 0.016])
    assert sessions[0].session_id == "shen/user_a/RawData/session"
    assert np.isfinite(session.features).all()


def test_shenstatic_loader_groups_sessions_by_user(tmp_path):
    root = tmp_path / "data"
    for user in ("user_a", "user_b"):
        raw_dir = root / user / "RawData"
        raw_dir.mkdir(parents=True)
        (raw_dir / "session.txt").write_text(
            "512 10 20 1000\n"
            "512 11 22 1016\n"
            "512 12 23 1032\n"
            "512 14 25 1048\n",
            encoding="utf-8",
        )

    sessions = load_shen_sessions(root)

    assert {session.session_id.split("/")[1] for session in sessions} == {"user_a", "user_b"}
    only_a = load_shen_sessions(root, user_ids={"user_a"})
    assert len(only_a) == 1
    assert only_a[0].session_id.split("/")[1] == "user_a"


def test_shenstatic_test_split_reserves_disjoint_users():
    sessions = [
        type(
            "Session",
            (),
            {"session_id": f"shen/user{user}/RawData/session{index}", "label": 0},
        )()
        for user in range(5)
        for index in range(3)
    ]

    training, testing = split_shen_sessions_by_user(sessions, test_fraction=0.2, seed=13)

    training_users = {session.session_id.split("/")[1] for session in training}
    testing_users = {session.session_id.split("/")[1] for session in testing}
    assert training_users.isdisjoint(testing_users)
    assert len(testing_users) == 1
    assert training_users | testing_users == {f"user{user}" for user in range(5)}
