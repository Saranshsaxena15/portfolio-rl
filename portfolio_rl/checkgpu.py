"""
check_gpu.py — Run this BEFORE train.py to verify your GPU is working.

Usage:
    python check_gpu.py

What it checks:
    1. Is PyTorch installed?
    2. Is it the CUDA version (not CPU-only)?
    3. Can it see your RTX 4050?
    4. Can it actually run a tensor on the GPU?
    5. Is cuDNN working (needed for fast attention)?
"""
import sys

print("="*55)
print("  GPU SETUP CHECKER FOR PORTFOLIO RL TRAINING")
print("="*55)

# ── Check 1: PyTorch installed ───────────────────────────────
try:
    import torch
    print(f"\n[PASS] PyTorch installed: version {torch.__version__}")
except ImportError:
    print("\n[FAIL] PyTorch not installed!")
    print("       Fix: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)

# ── Check 2: Is it CUDA build or CPU-only? ───────────────────
if "+cpu" in torch.__version__ or torch.version.cuda is None:
    print("\n[FAIL] You have the CPU-only version of PyTorch!")
    print("       Your GPU will NOT be used for training.")
    print("\n       Fix (uninstall CPU version, install CUDA version):")
    print("       pip uninstall torch torchvision torchaudio -y")
    print("       pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n       After reinstalling, run this script again.")
    sys.exit(1)
else:
    print(f"[PASS] CUDA build: {torch.version.cuda}")

# ── Check 3: Can CUDA be initialised? ────────────────────────
if not torch.cuda.is_available():
    print("\n[FAIL] torch.cuda.is_available() returned False!")
    print("       PyTorch is a CUDA build but can't find your GPU.")
    print("\n       Possible causes:")
    print("       1. NVIDIA drivers not installed or outdated")
    print("          Fix: Download latest drivers from https://www.nvidia.com/drivers")
    print("       2. CUDA version mismatch")
    print("          Check: nvidia-smi  (top right shows CUDA version)")
    print("          If CUDA < 12.1, use: --index-url https://download.pytorch.org/whl/cu118")
    print("       3. Running in a virtual environment without GPU passthrough")
    sys.exit(1)

# ── Check 4: GPU details ──────────────────────────────────────
n_gpus = torch.cuda.device_count()
print(f"\n[PASS] GPU detected ({n_gpus} GPU(s) found)")
for i in range(n_gpus):
    name = torch.cuda.get_device_name(i)
    props = torch.cuda.get_device_properties(i)
    vram  = props.total_memory / 1024**3
    cores = props.multi_processor_count
    print(f"\n       GPU {i}: {name}")
    print(f"       VRAM  : {vram:.1f} GB")
    print(f"       SMs   : {cores} (CUDA cores ~{cores*128})")
    
    if "4050" in name:
        print(f"\n       [RTX 4050 DETECTED]")
        print(f"       Recommended command:")
        print(f"       python train.py --market nifty --n_tickers 50 --timesteps 2500000")
        print(f"       Expected time: ~1.5 hours")
    elif "4060" in name:
        print(f"       Recommended: --timesteps 3000000 (~1.5 hrs)")
    elif "4070" in name:
        print(f"       Recommended: --timesteps 4000000 (~1.5 hrs)")
    elif "4080" in name or "4090" in name:
        print(f"       Recommended: --timesteps 6000000 (~2 hrs)")
    elif "3060" in name:
        print(f"       Recommended: --timesteps 2000000 (~1.5 hrs)")
    elif "3070" in name or "3080" in name:
        print(f"       Recommended: --timesteps 3000000 (~1.5 hrs)")

# ── Check 5: Run an actual GPU tensor op ─────────────────────
try:
    x = torch.randn(1000, 1000).cuda()
    y = torch.mm(x, x)
    torch.cuda.synchronize()
    print(f"\n[PASS] GPU tensor operations work correctly")
    print(f"       Ran 1000x1000 matrix multiply on GPU successfully")
except Exception as e:
    print(f"\n[FAIL] GPU tensor operation failed: {e}")
    sys.exit(1)

# ── Check 6: cuDNN (needed for attention layers) ──────────────
if torch.backends.cudnn.is_available():
    print(f"[PASS] cuDNN available: version {torch.backends.cudnn.version()}")
    print(f"       Attention layers will run at full speed")
else:
    print(f"[WARN] cuDNN not available — attention will be slower")
    print(f"       Try: pip install torch --index-url https://download.pytorch.org/whl/cu121")

# ── Check 7: Memory test ──────────────────────────────────────
free_mem = (torch.cuda.get_device_properties(0).total_memory
            - torch.cuda.memory_allocated(0)) / 1024**3
print(f"[PASS] Free VRAM: {free_mem:.1f} GB")

if free_mem < 2.0:
    print(f"[WARN] Less than 2GB free — close other GPU applications")
    print(f"       (games, other ML training, etc.)")
elif free_mem >= 4.0:
    print(f"       Sufficient for 50-stock training with batch_size=256")

# ── Final summary ─────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  ALL CHECKS PASSED - GPU READY FOR TRAINING")
print(f"{'='*55}")
print(f"\nRun this command to start training:")

name = torch.cuda.get_device_name(0)
if "4050" in name:
    cmd = "python train.py --market nifty --n_tickers 50 --timesteps 2500000"
elif "4060" in name:
    cmd = "python train.py --market nifty --n_tickers 50 --timesteps 3000000"
elif "4070" in name:
    cmd = "python train.py --market nifty --n_tickers 50 --timesteps 4000000"
elif any(x in name for x in ["4080","4090"]):
    cmd = "python train.py --market nifty --n_tickers 50 --timesteps 6000000"
else:
    cmd = "python train.py --market nifty --n_tickers 50 --timesteps 2500000"

print(f"\n  {cmd}\n")