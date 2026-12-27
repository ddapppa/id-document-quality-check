"""Penjaga komputer untuk pekerjaan berat: training, penyiapan data, dan evaluasi.

Selama pekerjaan berjalan, RAM, VRAM, suhu, dan daya GPU dicatat ke runs/logs setiap 2 detik. Setiap baris langsung
dipaksa tersimpan ke disk, jadi kondisi terakhir tetap terbaca walaupun komputer tiba-tiba macet.
Pekerjaan dihentikan dengan aman kalau salah satu batas di src/config.py terlewati.
"""
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import threading
import time

import psutil

from src import config

COLUMNS = ("time", "ram_percent", "ram_gb", "job_ram_gb", "cpu_percent", "vram_gb", "gpu_temperature", "gpu_watt", "gpu_percent", "note")
GB = 1024 ** 3


class SafeStop(SystemExit):
    """Pekerjaan sengaja dihentikan. Turunan SystemExit supaya tidak tertelan `except Exception` di pustaka lain."""


def write_safely(path: Path, data: bytes) -> None:
    """Pastikan isi file sudah sampai di disk sebelum menggantikan file lama.

    Penulisan biasa tertahan dulu di memori selama beberapa detik. Kalau komputer macet saat itu, isi file bisa
    menjadi nol semua walaupun ukurannya tampak normal.
    """
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # di Windows, antivirus kadang masih membuka file yang baru ditulis
            if attempt == 19:
                raise
            time.sleep(0.1)


def require_checkpoint(path: Path, resume: bool) -> None:
    """Cegah dua kekeliruan: melanjutkan training yang belum ada, dan menimpa training yang sudah berjalan."""
    if resume and not path.exists():
        raise SystemExit(f"Belum ada checkpoint di {path}, jadi tidak ada yang bisa dilanjutkan.")
    if path.exists() and not resume:
        raise SystemExit(f"Sudah ada checkpoint di {path}. Tambahkan --resume untuk melanjutkannya, atau pilih --name lain.")


def find_gpu():
    """GPU NVIDIA pertama, atau None kalau tidak ada atau sensornya tidak bisa dibaca."""
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return None


def job_memory() -> int:
    """RAM proses ini beserta proses anaknya, dalam byte."""
    process, total = psutil.Process(), 0
    for each in [process, *process.children(recursive=True)]:
        try:
            total += each.memory_info().rss
        except psutil.Error:  # proses anak itu baru saja selesai
            pass
    return total


class Guard:
    """Dipakai dengan `with`. Panggil check() di antara dua langkah kerja, atau map() untuk daftar pekerjaan.

    cores membatasi jumlah inti CPU, termasuk untuk proses anak dan thread buatan pustaka lain.
    minutes menghentikan pekerjaan setelah sekian menit, untuk uji singkat.
    """

    def __init__(self, name: str, cores: int = 2, minutes: float | None = None, need_gpu: bool = False) -> None:
        self.log_file = config.LOGS_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.cores, self.minutes, self.need_gpu = cores, minutes, need_gpu
        self.reason: str | None = None
        self._process, self._all_cores, self._gpu = psutil.Process(), [], None
        self._finished = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self) -> "Guard":
        self._start, self._gpu = time.monotonic(), find_gpu()
        if self.need_gpu and self._gpu is None:
            raise SafeStop("Suhu GPU tidak bisa dibaca, jadi pekerjaan di GPU tidak dimulai.")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.log_file.open("w", newline="", encoding="utf-8")
        self._write(COLUMNS)
        self._limit_cores()
        self._record("mulai")
        if self.reason:  # misalnya RAM sudah hampir penuh sebelum pekerjaan dimulai
            self.__exit__(SafeStop, None, None)
            self.check()
        self._thread.start()
        return self

    def __exit__(self, kind, error, trace) -> None:
        self._finished.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        # Log tanpa baris penutup ini berarti komputer macet atau prosesnya dimatikan paksa.
        self._write([time.strftime("%H:%M:%S"), *[None] * 8, "selesai" if kind is None else f"berhenti: {(self.reason if kind is SafeStop else str(error)) or kind.__name__}"])
        self._file.close()
        if self._all_cores:
            self._process.cpu_affinity(self._all_cores)

    def check(self) -> None:
        """Hentikan pekerjaan kalau ada batas yang sudah terlewati."""
        if self.reason:
            raise SafeStop(f"Dihentikan dengan aman: {self.reason}. Catatannya di {self.log_file}")

    def map(self, function: Callable, items: Iterable, workers: int = 1) -> Iterator:
        """Kerjakan function untuk setiap isi items, dengan urutan hasil yang sama."""
        if not 1 <= workers <= config.MAX_WORKERS:
            raise ValueError(f"Jumlah proses harus 1 sampai {config.MAX_WORKERS}, bukan {workers}")
        if workers == 1:
            for item in items:
                self.check()
                yield function(item)
            return
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            for result in pool.map(function, items, chunksize=8):
                self.check()
                yield result
        finally:
            pool.shutdown(cancel_futures=True)  # yang belum dikerjakan dibatalkan

    def _limit_cores(self) -> None:
        if not hasattr(self._process, "cpu_affinity"):  # tidak ada di macOS
            return
        self._all_cores = self._process.cpu_affinity()
        # Nomor genap didahulukan, karena di Windows nomor 0 dan 1 adalah inti fisik yang sama.
        self._process.cpu_affinity((self._all_cores[::2] + self._all_cores[1::2])[:self.cores])

    def _watch(self) -> None:
        psutil.cpu_percent()  # panggilan pertama di setiap thread selalu menghasilkan 0
        try:
            while not self._finished.wait(config.LOG_EVERY_SECONDS):
                self._record()
        except Exception as error:  # tanpa pencatat, pekerjaan tidak boleh diteruskan
            self.reason = self.reason or f"pencatat gagal membaca kondisi komputer ({error})"

    def _record(self, note: str = "") -> None:
        memory, gpu = psutil.virtual_memory(), self._read_gpu()
        self._write([time.strftime("%H:%M:%S"), memory.percent, (memory.total - memory.available) / GB, job_memory() / GB, psutil.cpu_percent(), *gpu, note])
        temperature = gpu[1]
        if memory.percent > config.MAX_RAM_PERCENT:
            reason = f"RAM {memory.percent:.0f}%, batasnya {config.MAX_RAM_PERCENT}%"
        elif temperature is not None and temperature > config.MAX_GPU_TEMPERATURE:
            reason = f"suhu GPU {temperature} C, batasnya {config.MAX_GPU_TEMPERATURE} C"
        elif self.minutes is not None and time.monotonic() - self._start >= self.minutes * 60:
            reason = f"waktu {self.minutes:g} menit sudah habis"
        else:
            return
        self.reason = self.reason or reason

    def _read_gpu(self) -> list:
        """VRAM (GB), suhu (C), daya (W), dan beban (%)."""
        if self._gpu is None:
            return [None] * 4
        import pynvml

        return [pynvml.nvmlDeviceGetMemoryInfo(self._gpu).used / GB, pynvml.nvmlDeviceGetTemperature(self._gpu, pynvml.NVML_TEMPERATURE_GPU),
                pynvml.nvmlDeviceGetPowerUsage(self._gpu) / 1000, pynvml.nvmlDeviceGetUtilizationRates(self._gpu).gpu]

    def _write(self, values: Iterable) -> None:
        csv.writer(self._file).writerow([round(value, 2) if isinstance(value, float) else value for value in values])
        self._file.flush()
        os.fsync(self._file.fileno())
