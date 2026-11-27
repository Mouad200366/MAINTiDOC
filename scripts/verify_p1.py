"""Exécute les contrôles P1 et produit un rapport JSON sans secret ni chemin machine."""
from datetime import datetime, timezone
from importlib import import_module, metadata
from pathlib import Path
import ctypes
import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from maintidoc.config import PROJECT_ROOT, load_settings
from maintidoc.db import verify_database

ROOT = PROJECT_ROOT
RESULTS = ROOT / "results"


def command(args, timeout=120):
    return subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def checked(args):
    proc = command(args)
    if proc.returncode:
        raise RuntimeError("Échec de commande externe")
    return proc.stdout.strip()


def tests(marker, filename):
    xml_path = RESULTS / filename
    proc = command([
        sys.executable, "-m", "pytest", "-m", marker, "-q",
        "--junitxml", str(xml_path),
    ])
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = {key: sum(int(s.get(key, "0")) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    return {
        "return_code": proc.returncode,
        "total": counts["tests"],
        "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
        "failed": counts["failures"], "errors": counts["errors"],
        "skipped": counts["skipped"],
        "duration_seconds": round(sum(float(s.get("time", "0")) for s in suites), 3),
        "cases": [{"name": c.get("name"), "passed": not any(
            c.find(tag) is not None for tag in ("failure", "error", "skipped")
        )} for c in root.iter("testcase")],
    }


def memory_snapshot():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
            ("available_extended", ctypes.c_ulonglong),
        ]
    value = MemoryStatus()
    value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        raise OSError("Mesure mémoire indisponible")
    return {
        "host_total_physical_bytes": value.total_physical,
        "host_available_physical_bytes": value.available_physical,
    }


def main():
    started = time.monotonic()
    RESULTS.mkdir(exist_ok=True)
    report = {
        "milestone": "P1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "infrastructure_only",
        "unresolved_issues": [],
    }

    def section(name, fn):
        try:
            report[name] = fn()
        except Exception as exc:
            # Pas de str(exc) : certaines bibliothèques incluent des paramètres sensibles.
            report[name] = {"status": "failed", "error_type": type(exc).__name__}
            report["unresolved_issues"].append(name)

    def python_environment():
        isolated = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
        correct = sys.version_info[:3] == (3, 11, 9)
        if not (isolated and correct):
            raise RuntimeError("Environnement Python inattendu")
        modules = ["maintidoc", "psycopg", "dotenv", "pytest"]
        for name in modules:
            import_module(name)
        packages = {
            d.metadata["Name"]: d.version for d in metadata.distributions()
            if d.metadata.get("Name")
        }
        result = command([sys.executable, "-m", "pip", "check"])
        if result.returncode:
            raise RuntimeError("pip check échoué")
        return {
            "version": ".".join(map(str, sys.version_info[:3])),
            "project_venv": isolated, "package_layout": "src/editable",
            "imports": {name: "passed" for name in modules},
            "packages": dict(sorted(packages.items())),
            "pip_check": {"return_code": result.returncode, "status": "passed"},
        }

    def docker():
        version, mode = checked(["docker", "info", "--format", "{{.ServerVersion}}|{{.OSType}}"]).split("|")
        health = checked(["docker", "inspect", "--format", "{{.State.Health.Status}}", "maintidoc-db"])
        image_id = checked(["docker", "inspect", "--format", "{{.Image}}", "maintidoc-db"])
        digests = json.loads(checked(["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", image_id]))
        ports = json.loads(checked(["docker", "inspect", "--format", "{{json .NetworkSettings.Ports}}", "maintidoc-db"]))
        mounts = json.loads(checked(["docker", "inspect", "--format", "{{json .Mounts}}", "maintidoc-db"]))
        volume_names = [m["Name"] for m in mounts if m.get("Type") == "volume"]
        if (mode != "linux" or health != "healthy" or not digests
                or ports.get("5432/tcp") != [{"HostIp": "127.0.0.1", "HostPort": "5433"}]
                or "maintidoc_pgdata" not in volume_names):
            raise RuntimeError("Configuration Docker inattendue")
        return {
            "engine_version": version, "container_mode": mode,
            "compose_version": checked(["docker", "compose", "version", "--short"]),
            "container": "maintidoc-db", "health": health,
            "image_tag": "pgvector/pgvector:pg16", "image_id": image_id,
            "image_repo_digests": digests, "ports": ports,
            "persistent_volumes": volume_names,
        }

    def initialization():
        codes = []
        for _ in range(2):
            proc = command([sys.executable, "scripts/init_db.py"])
            codes.append(proc.returncode)
            if proc.returncode:
                raise RuntimeError("Initialisation échouée")
        return {"return_codes": codes, "idempotence": "passed"}

    def hygiene():
        ignored = {
            path: command(["git", "check-ignore", "-q", "--", path]).returncode == 0
            for path in [".env", ".venv/", "__pycache__/probe.pyc",
                         "data/raw/probe.pdf", "results/probe.png",
                         "models/probe.safetensors", "pgdata/probe"]
        }
        tracked_secrets = checked(["git", "ls-files", "--", ".env", ".venv"])
        example_tracked = checked(["git", "ls-files", "--", ".env.example"]) == ".env.example"
        report_tracked = checked(["git", "ls-files", "--", "results/p1_verification.json"]) == "results/p1_verification.json"
        branch = checked(["git", "symbolic-ref", "--short", "HEAD"])
        remotes = checked(["git", "remote"])
        secret = load_settings().password.encode("utf-8")
        tracked_names = checked(["git", "ls-files", "-z"]).split("\0")
        secret_found = any(secret in (ROOT / name).read_bytes() for name in tracked_names if name)
        if not all(ignored.values()) or tracked_secrets or secret_found or not example_tracked or not report_tracked or remotes or branch != "main":
            raise RuntimeError("Hygiène Git invalide")
        return {"branch": branch, "remote_count": 0, "ignored": ignored,
                "env_example_versioned": example_tracked, "verification_report_versioned": report_tracked,
                "tracked_secrets": False, "credential_content_scan": "passed"}

    def resources():
        stat = json.loads(checked([
            "docker", "stats", "--no-stream", "--format", "{{json .}}", "maintidoc-db",
        ]))
        disk = shutil.disk_usage(ROOT)
        return {
            "measurement": "single_idle_snapshot_after_tests",
            "container_cpu_percent": stat["CPUPerc"],
            "container_memory": stat["MemUsage"],
            "container_memory_percent": stat["MemPerc"],
            "container_pids": int(stat["PIDs"]),
            "project_drive_free_bytes": disk.free,
            **memory_snapshot(),
        }

    section("python", python_environment)
    section("docker", docker)
    section("database_initialization", initialization)
    section("database", lambda: verify_database(load_settings()))
    section("unit_tests", lambda: tests("not integration", "unit-tests.xml"))
    section("integration_tests", lambda: tests("integration", "integration-tests.xml"))
    for key in ("unit_tests", "integration_tests"):
        value = report[key]
        if value.get("return_code", 1) != 0 or value.get("skipped", 0):
            if key not in report["unresolved_issues"]:
                report["unresolved_issues"].append(key)
    section("git_hygiene", hygiene)
    section("resources", resources)
    report["execution_seconds"] = round(time.monotonic() - started, 3)
    report["status"] = "passed" if not report["unresolved_issues"] else "failed"
    path = RESULTS / "p1_verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "unit_tests": report["unit_tests"].get("passed"),
        "integration_tests": report["integration_tests"].get("passed"),
        "unresolved_issues": report["unresolved_issues"],
        "report": "results/p1_verification.json",
    }, ensure_ascii=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
