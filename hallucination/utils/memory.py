"""Memory instrumentation helpers.
"""

import logging
import torch
import psutil

logger = logging.getLogger(__name__)


def log_memory_usage(stage: str = ""):
    """Log current memory usage"""
    try:
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1e9
            gpu_max = torch.cuda.max_memory_allocated() / 1e9
            gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"🧠 Memory {stage}: GPU {gpu_memory:.1f}GB/{gpu_total:.1f}GB (max: {gpu_max:.1f}GB)")

        process = psutil.Process()
        ram_usage = process.memory_info().rss / 1e9
        system_ram = psutil.virtual_memory().total / 1e9
        logger.info(f"🧠 Memory {stage}: RAM {ram_usage:.1f}GB/{system_ram:.1f}GB")
    except Exception as e:
        logger.debug(f"Memory monitoring failed: {e}")
