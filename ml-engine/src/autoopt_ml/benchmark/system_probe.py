import os
import platform
from typing import Any


def probe_system() -> dict[str, Any]:
    result: dict[str, Any] = {
        "os": platform.system(),
        "os_version": platform.release(),
        "python_version": platform.python_version(),
        "cpu_model": platform.processor() or "unknown",
    }

    try:
        import psutil
        result["cpu_cores"] = psutil.cpu_count(logical=True)
        result["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        mem = psutil.virtual_memory()
        result["ram_mb"] = mem.total // (1024 * 1024)
        result["ram_available_mb"] = mem.available // (1024 * 1024)
    except ImportError:
        result["cpu_cores"] = os.cpu_count()
        result["ram_mb"] = "unknown"

    try:
        import torch
        result["pytorch_version"] = torch.__version__
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            result["gpu_model"] = torch.cuda.get_device_name(0)
        else:
            result["gpu_model"] = None
    except ImportError:
        result["pytorch_version"] = None
        result["cuda_available"] = False
        result["gpu_model"] = None

    try:
        import transformers
        result["transformers_version"] = transformers.__version__
    except ImportError:
        result["transformers_version"] = None

    try:
        import onnxruntime
        result["onnxruntime_version"] = onnxruntime.__version__
    except ImportError:
        result["onnxruntime_version"] = None

    try:
        import optuna
        result["optuna_version"] = optuna.__version__
    except ImportError:
        result["optuna_version"] = None

    try:
        import optimum
        result["optimum_version"] = getattr(optimum, "__version__", None)
    except ImportError:
        result["optimum_version"] = None

    avx_flags = []
    try:
        with open("/proc/cpuinfo") as f:
            flags_line = next(line for line in f if line.startswith("flags"))
            all_flags = flags_line.strip().split(":")[1].split()
            avx_flags = [f for f in all_flags if f.startswith("avx")]
    except (OSError, FileNotFoundError):
        pass
    result["avx_flags"] = avx_flags
    result["has_avx2"] = "avx2" in avx_flags
    result["has_avx512"] = any(f.startswith("avx512") for f in avx_flags)

    return result
