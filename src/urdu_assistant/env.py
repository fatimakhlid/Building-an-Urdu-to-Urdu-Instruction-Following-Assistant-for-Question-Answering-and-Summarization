"""Hardware and environment detection for Colab runs.

Nothing here assumes a particular GPU. Every notebook calls ``describe_environment``
and stores the result next to its outputs, so the paper reports the hardware that
was actually used (the exact Colab GPU is not yet confirmed).
"""

from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, Iterable

DEFAULT_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "unsloth",
    "vllm",
    "llama-cpp-python",
    "sacrebleu",
    "datasets",
    "huggingface-hub",
    "rouge-score",
    "numpy",
    "pytest",
)


def package_versions(packages: Iterable[str] = DEFAULT_PACKAGES) -> Dict[str, str]:
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def describe_gpu() -> Dict:
    """GPU name, VRAM, compute capability, CUDA and BF16 support (CPU-safe)."""
    try:
        import torch
    except ImportError:
        return {"torch_installed": False, "cuda_available": False}

    info: Dict = {
        "torch_installed": True,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
    }
    if not info["cuda_available"]:
        return info
    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    info.update(
        {
            "device_count": torch.cuda.device_count(),
            "device_index": index,
            "gpu_name": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "total_vram_gb": round(total_bytes / 1024**3, 2),
            "free_vram_gb": round(free_bytes / 1024**3, 2),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    )
    return info


def describe_environment(packages: Iterable[str] = DEFAULT_PACKAGES) -> Dict:
    try:
        import google.colab  # noqa: F401

        in_colab = True
    except ImportError:
        in_colab = False
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "in_colab": in_colab,
        "gpu": describe_gpu(),
        "packages": package_versions(packages),
    }


def recommended_compute_dtype(gpu_info: Dict) -> str:
    """'bfloat16' on GPUs that support it (Ampere/Ada/Hopper), else 'float16'."""
    return "bfloat16" if gpu_info.get("bf16_supported") else "float16"
