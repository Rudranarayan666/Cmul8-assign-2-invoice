"""Collect exact runtime hardware, OS, Python, and OCR binary inventory."""

from __future__ import annotations

import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from typing import Any

from invoice_lab.config import TESSERACT_DEFAULT_CANDIDATES, utc_now_iso


def find_tesseract_binary() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    for cand in TESSERACT_DEFAULT_CANDIDATES:
        if pathlib.Path(cand).exists():
            return cand
    return None


def _run_cmd(cmd: list[str]) -> str | None:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10).strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None


def _sanitize_path(p: str | None) -> str | None:
    if not p:
        return None
    home = str(pathlib.Path.home())
    if p.lower().startswith(home.lower()):
        return "<USER_HOME>" + p[len(home):]
    return p


def collect_environment_inventory(workspace_root: pathlib.Path) -> dict[str, Any]:
    tess_bin = find_tesseract_binary()
    tess_ver = _run_cmd([tess_bin, "--version"]) if tess_bin else None
    tess_langs = _run_cmd([tess_bin, "--list-langs"]) if tess_bin else None
    gpu_info = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    cuda_banner = _run_cmd(["nvidia-smi"])
    cuda_version = None
    if cuda_banner:
        for line in cuda_banner.splitlines():
            if "CUDA Version:" in line:
                cuda_version = line.split("CUDA Version:")[-1].strip().rstrip("|").strip()
                break

    usage = shutil.disk_usage(workspace_root)
    ram_total_gb = None
    ram_avail_gb = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_avail_gb = round(vm.available / (1024**3), 2)
    except Exception:
        pass

    bins = {}
    for name in ("python", "uv", "git", "tesseract", "pdftoppm", "pdfinfo", "gs", "nvidia-smi", "label-studio"):
        raw = shutil.which(name) or (tess_bin if name == "tesseract" else None)
        bins[name] = _sanitize_path(raw)

    return {
        "generated_at_utc": utc_now_iso(),
        "os": platform.platform(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "python_version": sys.version,
        "python_executable": _sanitize_path(sys.executable),
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_total_gb": round(usage.total / (1024**3), 2),
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "gpu": gpu_info,
        "cuda_driver_max_version": cuda_version,
        "tesseract_binary": _sanitize_path(tess_bin),
        "tesseract_version": tess_ver.splitlines()[0] if tess_ver else None,
        "tesseract_langs": [
            ln.strip() for ln in (tess_langs or "").splitlines()[1:] if ln.strip()
        ],
        "binaries": bins,
        "uv_version": _run_cmd(["uv", "--version"]),
        "git_version": _run_cmd(["git", "--version"]),
    }


def write_environment_inventory(out_path: pathlib.Path, workspace_root: pathlib.Path) -> dict[str, Any]:
    data = collect_environment_inventory(workspace_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
