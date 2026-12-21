# Attention bottleneck in Wan 2.1 1.3B, for a TITAN RTX

What and why: `DESIGN.md`. Background: `LITERATURE.md`. No training, no video generation, no downloads except Python packages.

## 1. Install (about 3 GB download, 7 GB on disk)

Needs an x86-64 PC with Python 3.10 to 3.13 and an NVIDIA driver, version 525 or newer on Linux, 528 on Windows (`nvidia-smi` shows it). CUDA itself need not be installed.

```
tar xzf wan_bottleneck.tar.gz && cd titan
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Do not install `flash-attn` or `xformers`: the first does not support this card, the second is not needed. PyTorch is pinned to 2.9.1 with CUDA 12.6 because it supports Turing and older drivers.

## 2. Check (about 2 minutes)

```
python tests.py model               # same output as the official Wan code (processor only)
python tests.py decoder
python check_gpu.py                 # is the GPU ready? must end with READY
python bench.py --smoke             # the whole program at tiny sizes
```

`check_gpu.py` also prints the expected running time. If it is over 25 minutes, stop and look at why.

## 3. Run (about 4 to 10 minutes, stops itself at 25)

Close other programs that use the GPU, and use mains power.

```
python bench.py
python analyze.py
```

Results: `results/summary.md` (verdict and tables), `results/bottleneck.png`, `results/raw.json` (every timing). Copy the whole `results` folder back.

- Interrupted? Run `bench.py` again; finished steps are kept. Used up its time? Add `--minutes 35`.
- To start over, rename `results/raw.json`.

## Optional: real weights (2.8 GB)

Only the FP16 check gains from them; speed is the same. Copy `wan2.1_t2v_1.3B_bf16.safetensors` from the Mac (`ncm2/bottleneck/pilot/weights/`) or fetch it:

```
curl -L -O https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors
sha256sum wan2.1_t2v_1.3B_bf16.safetensors     # 6f999b0d6cb9a72b3d98ac386ed96f57f8cecae13994a69232514ea4974ad5fd
python bench.py --weights wan2.1_t2v_1.3B_bf16.safetensors --out results_real
python analyze.py results_real
```

## Problems

| message | do this |
|---|---|
| PyTorch sees no GPU | update the driver; check that `python -c "import torch; print(torch.__version__)"` ends in `+cu126` |
| memory-efficient attention does not run | stop; without it the results would mean something else |
| out of memory: decoder 720p | expected on a busy card; the FP16 decoder is used instead |
| NO CONCLUSION: repeats or drift | another program used the GPU, or it was too hot; let it cool and run again |

## Files

`wan_dit.py` transformer with time marks; `vae.py` timed decoder; `check_gpu.py`, `bench.py`, `analyze.py`, `tests.py`; `third_party/wan` official Wan 2.1 files, unchanged (Apache 2.0, commit 9737cba); `text/cat.pt` one ready-made prompt encoding, used only with real weights.
