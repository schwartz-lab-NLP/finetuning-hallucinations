"""Accelerate / SLURM initialisation.
"""

import logging
import os
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


def setup_accelerate_for_slurm(mixed_precision="bf16"):
    """
    Automatically configure Accelerate for SLURM environments
    This function detects SLURM environment variables and sets up Accelerate accordingly
    """
    # Check if we're in a SLURM environment
    slurm_gpus = os.environ.get('SLURM_GPUS_PER_NODE')
    slurm_nodes = os.environ.get('SLURM_NNODES', '1')
    slurm_rank = os.environ.get('SLURM_PROCID', '0')

    if not slurm_gpus:
        logger.info("Not in SLURM environment, using default Accelerate config")
        return None

    # Parse GPU count from SLURM - handle various cluster formats
    if slurm_gpus.isdigit():
        num_gpus = int(slurm_gpus)
    else:
        # Handle various formats:
        # - "4(x4)" or "4,4,4,4" (standard SLURM)
        # - "gg:g4:3" (your cluster format)
        # - "gpu:3" (standard format)

        # First, try to extract from your cluster's format "gg:g4:3"
        if ':' in slurm_gpus:
            parts = slurm_gpus.split(':')
            if len(parts) >= 3 and parts[0] == 'gg' and parts[1].startswith('g'):
                try:
                    num_gpus = int(parts[2])
                    logger.info(f"Detected cluster-specific format: {slurm_gpus} -> {num_gpus} GPUs")
                except ValueError:
                    num_gpus = 1
            else:
                # Try to extract number from other formats
                num_gpus = sum(int(x) for x in slurm_gpus.replace('(', '').replace(')', '').split(',') if x.isdigit())
        else:
            # Handle formats like "4(x4)" or "4,4,4,4"
            num_gpus = sum(int(x) for x in slurm_gpus.replace('(', '').replace(')', '').split(',') if x.isdigit())

    logger.info(f"🚀 Detected SLURM environment: {num_gpus} GPUs, {slurm_nodes} nodes, rank {slurm_rank}")

    # Create config directory
    config_dir = Path.home() / ".cache" / "huggingface" / "accelerate"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Set NCCL environment variables for better stability
    os.environ['NCCL_DEBUG'] = 'INFO'
    os.environ['NCCL_TIMEOUT'] = '1800'  # 30 minutes timeout
    os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'
    os.environ['NCCL_IB_DISABLE'] = '1'  # Disable InfiniBand if causing issues
    os.environ['NCCL_P2P_DISABLE'] = '1'  # Disable P2P if causing issues
    os.environ['NCCL_SOCKET_IFNAME'] = 'lo'  # Use loopback interface

    # Accelerate configuration with NCCL optimizations
    config = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "MULTI_GPU",
        "downcast_bf16": "no",
        "gpu_ids": "all",
        "machine_rank": int(slurm_rank),
        "main_training_function": "main",
        "mixed_precision": mixed_precision,
        "num_machines": int(slurm_nodes),
        "num_processes": num_gpus,
        "rdzv_backend": "static",
        "same_network": True,
        "tpu_env": [],
        "tpu_use_cluster": False,
        "tpu_use_sudo": False,
        "use_cpu": False
    }

    # Save configuration
    config_file = config_dir / "default_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.info(f"✅ Accelerate configured for SLURM:")
    logger.info(f"   📁 Config: {config_file}")
    logger.info(f"   🖥️  GPUs: {num_gpus}")
    logger.info(f"   🎯 Precision: {mixed_precision}")

    # Set environment variables
    os.environ['ACCELERATE_USE_CPU'] = 'false'
    os.environ['ACCELERATE_MIXED_PRECISION'] = mixed_precision
    os.environ['ACCELERATE_DISTRIBUTED_TYPE'] = 'MULTI_GPU'
    os.environ['ACCELERATE_NUM_PROCESSES'] = str(num_gpus)
    os.environ['ACCELERATE_GPU_IDS'] = 'all'
    os.environ['ACCELERATE_MACHINE_RANK'] = slurm_rank
    os.environ['ACCELERATE_NUM_MACHINES'] = slurm_nodes

    return num_gpus
