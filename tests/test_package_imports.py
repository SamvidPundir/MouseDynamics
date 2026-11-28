import importlib


def test_canonical_package_imports():
    modules = (
        "model.model",
        "model.mim_net",
        "dataset.dataset",
        "dataset.db_gan_loader",
        "dataset.balabit_loader",
        "dataset.shenstatic_loader",
        "features.trajectory_features",
        "preprocessing.track_a_features",
    )

    for name in modules:
        assert importlib.import_module(name) is not None


def test_package_public_exports():
    from dataset import (
        MouseWindowDataset,
        load_balabit_sessions,
        load_db_gan_sessions,
        load_shen_sessions,
        split_shen_sessions_by_user,
    )
    from features import parse_session_file
    from model import MIMNet, TrajectoryTransformer
    from preprocessing import SessionData

    assert all((
        MouseWindowDataset,
        load_db_gan_sessions,
        load_balabit_sessions,
        load_shen_sessions,
        split_shen_sessions_by_user,
        parse_session_file,
        MIMNet,
        TrajectoryTransformer,
        SessionData,
    ))
