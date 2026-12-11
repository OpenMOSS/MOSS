import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import moss_inference  # noqa: E402


class _SnapshotDownloadCalled(Exception):
    pass


def test_init_model_parallelism_downloads_missing_model_dir(monkeypatch, tmp_path):
    missing_dir = str(tmp_path / "not-a-local-checkpoint")
    requested = []

    def fake_snapshot_download(repo_id):
        requested.append(repo_id)
        raise _SnapshotDownloadCalled

    monkeypatch.setattr(moss_inference, "snapshot_download", fake_snapshot_download)

    with pytest.raises(_SnapshotDownloadCalled):
        moss_inference.Inference.Init_Model_Parallelism(None, raw_model_dir=missing_dir)

    assert requested == [missing_dir]
