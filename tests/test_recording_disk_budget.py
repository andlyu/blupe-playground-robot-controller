import json
import time
from types import SimpleNamespace

import pytest

from YAM_control import recording_disk_budget as budget
from YAM_control.training_recorder import CAMERAS, EpisodeRecorder


class Frames:
    closed = False

    def capture(self):
        return {role: {'jpeg': b'\xff\xd8test', 'monotonic': time.monotonic(), 'sequence': 1}
                for role in CAMERAS}

    def close(self):
        self.closed = True


def make_recorder(root, frames):
    arm = SimpleNamespace(joints_rad=(0,) * 6, gripper=0.5)
    state = SimpleNamespace(left=arm, right=arm)
    return EpisodeRecorder(root, 'ep_budget', lambda: (state, None), frames=frames)


def test_rejects_insufficient_space_before_creating_an_episode(tmp_path, monkeypatch):
    monkeypatch.setenv('YAM_RECORDING_RESERVE_GIB', '10')
    monkeypatch.setattr(budget.os, 'statvfs', lambda _: SimpleNamespace(f_bavail=0, f_frsize=1))
    with pytest.raises(budget.RecordingDiskReserveError):
        make_recorder(tmp_path, Frames())
    assert not list(tmp_path.iterdir())


def test_rechecks_admission_before_starting_writer(tmp_path, monkeypatch):
    monkeypatch.setenv('YAM_RECORDING_RESERVE_GIB', '10')
    available = SimpleNamespace(f_bavail=100 * budget.GIB, f_frsize=1)
    monkeypatch.setattr(budget.os, 'statvfs', lambda _: available)
    frames = Frames()
    recorder = make_recorder(tmp_path, frames)

    available.f_bavail = 0
    with pytest.raises(budget.RecordingDiskReserveError):
        recorder.start()

    assert recorder.status()['status'] == 'recording_failed'
    assert frames.closed
    assert not recorder.thread.is_alive()
    assert not list(tmp_path.iterdir())


def test_partial_recording_is_marked_failed_when_reserve_is_hit(tmp_path, monkeypatch):
    monkeypatch.setenv('YAM_RECORDING_RESERVE_GIB', '10')
    monkeypatch.setattr(budget, 'PROBE_INTERVAL_S', 0)
    episode_reads = 0

    def capacity(path):
        nonlocal episode_reads
        if path.name == 'ep_budget':
            episode_reads += 1
        return SimpleNamespace(f_bavail=(100 if episode_reads < 2 else 10) * budget.GIB, f_frsize=1)

    monkeypatch.setattr(budget.os, 'statvfs', capacity)
    frames = Frames()
    recorder = make_recorder(tmp_path, frames)
    recorder.start()
    recorder.thread.join(3)
    if recorder.thread.is_alive():
        recorder.finish('test_timeout')
        recorder.thread.join(3)
        pytest.fail('Recorder did not stop when the disk reserve was hit')

    manifest = json.loads((recorder.path / 'manifest.json').read_text())
    assert manifest['status'] == 'recording_failed'
    assert manifest['recording_storage_error']['error_type'] == 'RecordingDiskReserveError'
    assert manifest['rows'] == 1
    assert len(list((recorder.path / 'images').iterdir())) == len(CAMERAS)
    assert frames.closed
