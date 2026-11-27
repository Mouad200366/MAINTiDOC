"""Mesures ponctuelles et échantillonnées, sans dépendance système supplémentaire."""
import ctypes
import json
import subprocess
import threading
import time


def snapshot():
    record = {"elapsed_time": time.monotonic()}
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            memory, utilization = proc.stdout.strip().splitlines()[0].split(",")
            record.update({"gpu_memory_used_mib": int(memory), "gpu_utilization_percent": int(utilization)})
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (key, ctypes.c_ulonglong) for key in [
                "total", "available", "total_page", "available_page",
                "total_virtual", "available_virtual", "extended"]]
    try:
        value = Memory()
        value.length = ctypes.sizeof(value)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            record.update({"ram_total_bytes": value.total, "ram_available_bytes": value.available})
    except AttributeError:
        pass
    return record


class ResourceMonitor:
    def __init__(self, interval=2):
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()

    def __enter__(self):
        self.started = time.perf_counter()
        self.samples.append(snapshot())
        def poll():
            while not self.stop.wait(self.interval):
                self.samples.append(snapshot())
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=12)
        self.samples.append(snapshot())
        self.duration = time.perf_counter() - self.started

    def evidence(self):
        return {
            "wall_seconds": round(self.duration, 3), "sample_count": len(self.samples),
            "sampling_interval_seconds": self.interval,
            "sampled_peak_gpu_memory_mib": max((s.get("gpu_memory_used_mib", 0) for s in self.samples), default=0),
            "sampled_peak_gpu_utilization_percent": max((s.get("gpu_utilization_percent", 0) for s in self.samples), default=0),
            "minimum_available_ram_bytes": min((s["ram_available_bytes"] for s in self.samples
                                                 if "ram_available_bytes" in s), default=None),
            "measurement_limit": "sampled values; not a guaranteed instantaneous peak",
        }
