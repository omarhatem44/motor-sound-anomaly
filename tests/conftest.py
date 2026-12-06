"""Shared fixtures: small synthetic datasets generated once per test session."""

from __future__ import annotations

import pytest

from motorsound.synth import write_dataset


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    write_dataset(root, machine_ids=("id_00",), n_normal=30, n_abnormal=9, duration_s=4.0, seed=1)
    return root
