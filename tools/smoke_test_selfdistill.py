"""
Smoke test for self-distillation + ZeRO-3 on the cluster.
Runs through each critical step with detailed diagnostics so we know exactly where it breaks.
"""
import os
import sys
import subprocess

# ── CUDA_HOME bootstrap (must be before any torch/deepspeed import) ──────────
if not os.environ.get('CUDA_HOME'):
    try:
        _nvcc = subprocess.check_output(['which', 'nvcc'], stderr=subprocess.DEVNULL).decode().strip()
        if _nvcc:
            os.environ['CUDA_HOME'] = os.path.realpath(os.path.dirname(os.path.dirname(_nvcc)))
    except Exception:
        pass
if not os.environ.get('CUDA_HOME'):
    for _p in ['/usr/local/APP/nvidia/cuda/12.8.1', '/usr/local/cuda']:
        if os.path.isdir(_p):
            os.environ['CUDA_HOME'] = _p
            break

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
torch.backends.cuda.enable_cudnn_sdp(False)

try:
    import deepspeed as _ds_preload  # noqa: F401
    print(f"[pre-import] deepspeed {_ds_preload.__version__} OK", flush=True)
except Exception as _e:
    print(f"[pre-import] deepspeed FAILED: {_e}", flush=True)

import copy
import json
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────

RANK       = int(os.environ.get('RANK', 0))
LOCAL_RANK = int(os.environ.get('LOCAL_RANK', 0))
WORLD_SIZE = int(os.environ.get('WORLD_SIZE', 1))
MODEL_NAME = "Qwen/Qwen2.5-7B"


def mem():
    if not torch.cuda.is_available():
        return "no-cuda"
    free, total = torch.cuda.mem_get_info()
    used = total - free
    return f"used={used/1024**3:.2f}GB free={free/1024**3:.2f}GB total={total/1024**3:.2f}GB"


def log(msg):
    print(f"[rank{RANK}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Environment
# ─────────────────────────────────────────────────────────────────────────────
log("=" * 60)
log("STEP 1: Environment")
log("=" * 60)
log(f"Python      : {sys.version.split()[0]}")
log(f"PyTorch     : {torch.__version__}")
log(f"CUDA_HOME   : {os.environ.get('CUDA_HOME', 'NOT SET')}")
log(f"WORLD_SIZE  : {WORLD_SIZE}")
log(f"RANK        : {RANK}  LOCAL_RANK: {LOCAL_RANK}")
log(f"CUDA avail  : {torch.cuda.is_available()}")
log(f"GPU count   : {torch.cuda.device_count()}")
log(f"GPU memory  : {mem()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Accelerator + ZeRO-3 init
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 2: Accelerator init (ZeRO-3)")
log("=" * 60)

from accelerate import Accelerator

ds_cfg_path = Path(__file__).parent / "deepspeed_zero3.json"
log(f"DeepSpeed config: {ds_cfg_path}  exists={ds_cfg_path.exists()}")

try:
    from accelerate import DeepSpeedPlugin
    with open(ds_cfg_path) as _f:
        ds_cfg = json.load(_f)
    ds_plugin = DeepSpeedPlugin(
        hf_ds_config=ds_cfg,
        zero3_init_flag=False,
        zero3_save_16bit_model=True,
    )
    accelerator = Accelerator(
        mixed_precision='bf16',
        deepspeed_plugin=ds_plugin,
    )
    log(f"✅ Accelerator with DeepSpeedPlugin created")
except Exception as e:
    log(f"❌ Accelerator init FAILED: {e}")
    raise

log(f"num_processes : {accelerator.num_processes}")
log(f"is_main       : {accelerator.is_main_process}")
log(f"device        : {accelerator.device}")

_ds_plugin_state = getattr(accelerator.state, 'deepspeed_plugin', None)
if _ds_plugin_state:
    log(f"✅ deepspeed_plugin present, zero_stage={_ds_plugin_state.zero_stage}")
else:
    log("❌ deepspeed_plugin is None — ZeRO-3 NOT active!")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Model loading (CPU for ZeRO-3)
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 3: Model loading")
log("=" * 60)

_zero3_active = (
    _ds_plugin_state is not None
    and getattr(_ds_plugin_state, 'zero_stage', 0) == 3
)
log(f"ZeRO-3 active: {_zero3_active}")

from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, padding_side='left')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
log("Tokenizer loaded")

if _zero3_active:
    # ZeRO-3: must NOT pass device_map — DeepSpeed manages placement via prepare()
    model_kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                        trust_remote_code=True, low_cpu_mem_usage=True)
    log("Loading model without device_map (ZeRO-3 manages placement)")
else:
    model_kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                        trust_remote_code=True, low_cpu_mem_usage=True,
                        device_map={"": accelerator.local_process_index})
    log(f"Loading model on GPU {accelerator.local_process_index} (DDP)")

try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
    log(f"✅ Model loaded. GPU: {mem()}")
    first_p = next(model.parameters())
    log(f"   First param device={first_p.device}  dtype={first_p.dtype}")
except Exception as e:
    log(f"❌ Model load FAILED: {e}")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — accelerator.prepare()
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 4: accelerator.prepare()")
log("=" * 60)

from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=1e-5)

# DeepSpeed needs a concrete batch size (not "auto") when no dataloader is passed to prepare()
if _zero3_active:
    accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = 2
    accelerator.state.deepspeed_plugin.deepspeed_config['train_batch_size'] = 2 * WORLD_SIZE

try:
    model, optimizer = accelerator.prepare(model, optimizer)
    log(f"✅ prepare() done. GPU: {mem()}")
    log(f"   Model type: {type(model).__name__}")
    # Check param device after sharding
    try:
        with deepspeed.zero.GatheredParameters(list(accelerator.unwrap_model(model).parameters())[:1]):
            _p = next(iter(accelerator.unwrap_model(model).parameters()))
            log(f"   Param device after prepare (gathered): {_p.device}")
    except Exception:
        _p = next(iter(model.parameters()))
        log(f"   Param device after prepare: {_p.device}")
except Exception as e:
    log(f"❌ prepare() FAILED: {e}")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Forward pass (sanity check)
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 5: Forward pass (2 samples, no teacher)")
log("=" * 60)

try:
    inputs = tokenizer(
        ["What is the capital of France?", "What is the capital of Germany?"],
        return_tensors="pt", padding=True
    ).to(accelerator.device)

    model.train()
    outputs = model(**inputs, labels=inputs['input_ids'])
    loss = outputs.loss
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    log(f"✅ Forward+backward OK. loss={loss.item():.4f}  GPU: {mem()}")
except Exception as e:
    log(f"❌ Forward pass FAILED: {e}")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Teacher snapshot
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 6: Teacher snapshot")
log("=" * 60)
log(f"GPU before snapshot: {mem()}")

try:
    import deepspeed
    unwrapped = accelerator.unwrap_model(model)

    if _zero3_active:
        # Gather ONE parameter at a time to a CPU state dict.
        # This never needs more than ~50 MB of extra GPU memory (one tensor at a time)
        # vs the 15 GB needed to gather the entire 7.5B model at once.
        log("ZeRO-3 path: layer-by-layer gather to CPU state dict")
        cpu_state = {}
        _n_params = 0
        for name, param in unwrapped.named_parameters():
            with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                if RANK == 0:
                    cpu_state[name] = param.data.detach().cpu().to(torch.bfloat16).clone()
            _n_params += 1
        if WORLD_SIZE > 1:
            torch.distributed.barrier()
        log(f"   Gathered {_n_params} params. GPU after loop: {mem()}")

        if RANK == 0:
            # Load teacher onto GPU 0. Optimizer states are now on CPU (offload_optimizer),
            # so GPU 0 has ~8 GB used after training step — plenty of room for 15 GB teacher.
            teacher = AutoModelForCausalLM.from_config(unwrapped.config)
            missing, unexpected = teacher.load_state_dict(cpu_state, strict=True)
            if missing:
                log(f"   WARNING: missing keys: {missing[:3]}")
            teacher = teacher.to(torch.bfloat16).to(accelerator.device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            _n = sum(p.numel() for p in teacher.parameters()) / 1e9
            log(f"✅ Teacher on {accelerator.device}. {_n:.2f}B params. GPU: {mem()}")
        else:
            teacher = None
            log(f"(rank {RANK}: teacher=None, only rank 0 holds teacher)")
        log(f"✅ ZeRO-3 snapshot OK. GPU: {mem()}")
    else:
        log("DDP path: deepcopy with cleanup")
        for p in unwrapped.parameters():
            p.grad = None
        for state in optimizer.state.values():
            for k, v in list(state.items()):
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    state[k] = v.cpu()
        torch.cuda.empty_cache()
        log(f"   GPU after cleanup: {mem()}")
        teacher = copy.deepcopy(unwrapped).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        log(f"✅ DDP snapshot OK. GPU after: {mem()}")

    if teacher is not None:
        _td = next(teacher.parameters()).device
        log(f"   Teacher first param device: {_td}")

except Exception as e:
    log(f"❌ Teacher snapshot FAILED: {e}")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Training step WITH teacher (KD loss)
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("STEP 7: Training step WITH teacher (KD loss)")
log("=" * 60)
log(f"GPU before: {mem()}")

try:
    inputs = tokenizer(
        ["What is the capital of France?", "What is the capital of Germany?"],
        return_tensors="pt", padding=True
    ).to(accelerator.device)

    model.train()
    student_out = model(**inputs, labels=inputs['input_ids'])
    ce_loss = student_out.loss

    import torch.nn.functional as F

    if _zero3_active:
        # Teacher is on GPU 0 only. Compute logits there, broadcast to all ranks.
        _bs, _seq = inputs['input_ids'].shape
        _vocab = unwrapped.config.vocab_size
        if RANK == 0:
            with torch.no_grad():
                _t_inp = {k: v.to(accelerator.device) for k, v in inputs.items() if k != 'labels'}
                teacher_logits_gpu = teacher(**_t_inp).logits.to(torch.bfloat16)
            log(f"   Teacher logits computed on GPU 0. GPU: {mem()}")
        else:
            teacher_logits_gpu = torch.empty(_bs, _seq, _vocab, dtype=torch.bfloat16,
                                             device=accelerator.device)
        if WORLD_SIZE > 1:
            torch.distributed.broadcast(teacher_logits_gpu, src=0)
    else:
        with torch.no_grad():
            _td = next(teacher.parameters()).device
            teacher_inputs = {k: v.to(_td) for k, v in inputs.items() if k != 'labels'}
            teacher_logits_gpu = teacher(**teacher_inputs).logits.to(accelerator.device)

    T = 2.0
    kd_loss = F.kl_div(
        F.log_softmax(student_out.logits / T, dim=-1),
        F.softmax(teacher_logits_gpu / T, dim=-1),
        reduction='batchmean'
    ) * (T ** 2)
    loss = ce_loss + kd_loss

    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    log(f"✅ KD training step OK. ce={ce_loss.item():.4f} kd={kd_loss.item():.4f}  GPU: {mem()}")

except Exception as e:
    log(f"❌ KD training step FAILED: {e}")
    raise

log("")
log("=" * 60)
log("✅ ALL STEPS PASSED")
log("=" * 60)
