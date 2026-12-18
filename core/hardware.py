import importlib.util
import os
import platform
from dataclasses import dataclass


@dataclass
class HardwareInfo:
    operating_system: str
    processor: str
    logical_processors: int
    total_memory_gb: float | None
    torch_available: bool
    cuda_available: bool
    gpu_name: str | None
    cuda_device_count: int


def detect_hardware() -> HardwareInfo:
    total_memory_gb = None

    try:
        import psutil

        total_memory_gb = round(
            psutil.virtual_memory().total / (1024**3),
            2,
        )
    except ImportError:
        pass

    torch_available = importlib.util.find_spec("torch") is not None

    cuda_available = False
    gpu_name = None
    cuda_device_count = 0

    if torch_available:
        try:
            import torch

            cuda_available = torch.cuda.is_available()

            if cuda_available:
                cuda_device_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)

        except (ImportError, RuntimeError):
            cuda_available = False
            gpu_name = None
            cuda_device_count = 0

    return HardwareInfo(
        operating_system=platform.platform(),
        processor=platform.processor() or platform.machine(),
        logical_processors=os.cpu_count() or 1,
        total_memory_gb=total_memory_gb,
        torch_available=torch_available,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        cuda_device_count=cuda_device_count,
    )
