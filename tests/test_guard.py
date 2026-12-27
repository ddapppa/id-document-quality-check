import csv
import time

import psutil
import pytest

from src import config
from src.guard import Guard, SafeStop, require_checkpoint, write_safely


@pytest.fixture(autouse=True)
def quiet_computer(tmp_path, monkeypatch):
    """Hasil tes tidak boleh bergantung pada kondisi komputer yang menjalankannya."""
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "LOG_EVERY_SECONDS", 0.05)
    monkeypatch.setattr(config, "MAX_RAM_PERCENT", 101)
    monkeypatch.setattr("src.guard.find_gpu", lambda: None)


def rows_of(guard):
    with guard.log_file.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def slow_step(number):
    time.sleep(0.01)
    return number


@pytest.mark.parametrize("workers", [1, 2])
def test_results_keep_their_order(workers):
    with Guard("test") as guard:
        assert list(guard.map(abs, range(-20, 0), workers)) == list(range(20, 0, -1))
    assert rows_of(guard)[-1]["note"] == "selesai"


def test_more_than_two_processes_are_refused():
    with Guard("test") as guard, pytest.raises(ValueError):
        list(guard.map(abs, [1], workers=3))


def test_log_can_be_read_while_the_job_is_running():
    with Guard("test") as guard:
        time.sleep(0.5)
        rows = rows_of(guard)
    assert rows[0]["note"] == "mulai" and len(rows) >= 3
    assert float(rows[-1]["ram_gb"]) > 0 and float(rows[-1]["job_ram_gb"]) > 0


def test_job_does_not_start_when_ram_is_already_full(monkeypatch):
    monkeypatch.setattr(config, "MAX_RAM_PERCENT", 0)
    guard = Guard("test")
    with pytest.raises(SafeStop, match="RAM"), guard:
        pytest.fail("pekerjaan tetap dimulai")
    assert rows_of(guard)[-1]["note"].startswith("berhenti: RAM")


def test_hot_gpu_stops_the_job_between_two_steps(monkeypatch):
    temperatures = iter([60, 84, 85])
    monkeypatch.setattr(Guard, "_read_gpu", lambda self: [4.0, next(temperatures, 86), 150.0, 99])
    done = []
    with pytest.raises(SafeStop, match="suhu GPU 86 C"), Guard("test") as guard:
        for number in guard.map(slow_step, range(1000)):
            done.append(number)
    assert 0 < len(done) < 1000


def test_trial_ends_after_the_given_minutes():
    with pytest.raises(SafeStop, match="menit"), Guard("test", minutes=0.2 / 60) as guard:
        list(guard.map(slow_step, range(1000)))


def test_gpu_job_needs_a_readable_temperature():
    with pytest.raises(SafeStop, match="Suhu GPU"), Guard("test", need_gpu=True):
        pytest.fail("pekerjaan tetap dimulai")


@pytest.mark.skipif(not hasattr(psutil.Process, "cpu_affinity"), reason="macOS tidak bisa membatasi inti CPU")
def test_cpu_limit_is_lifted_afterwards():
    process = psutil.Process()
    before = process.cpu_affinity()
    with Guard("test", cores=1):
        assert len(process.cpu_affinity()) == 1
    assert process.cpu_affinity() == before


def test_safe_write_replaces_the_old_file(tmp_path):
    target = tmp_path / "result.bin"
    target.write_bytes(b"lama")
    write_safely(target, b"baru")
    assert target.read_bytes() == b"baru" and not list(tmp_path.glob("*.tmp"))


def test_running_training_is_not_overwritten_by_accident(tmp_path):
    checkpoint = tmp_path / "last.pt"
    with pytest.raises(SystemExit, match="Belum ada checkpoint"):
        require_checkpoint(checkpoint, resume=True)
    require_checkpoint(checkpoint, resume=False)
    checkpoint.touch()
    with pytest.raises(SystemExit, match="Sudah ada checkpoint"):
        require_checkpoint(checkpoint, resume=False)
    require_checkpoint(checkpoint, resume=True)
