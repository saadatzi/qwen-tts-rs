# Qwen 3 TTS (1.7B CustomVoice CUDA BF16) — Clone, Build, and Run

This document explains how to clone the `qwen3-tts-rs` repository, obtain the 1.7B CustomVoice (CUDA BF16) model, build the project, and run example commands to generate TTS audio.

> Assumptions:
- You're on Windows with CUDA-capable GPU and appropriate drivers and CUDA toolkit installed.
- You have Rust (stable) and `cargo` installed.
- You have `git` installed and network access to clone and download models.
- You will run commands in a PowerShell terminal (or adapt to bash).

## 1 — Clone the repo

```powershell
# clone the repository
git clone https://github.com/TrevorS/qwen3-tts-rs.git
cd qwen3-tts-rs
```

## 2 — Acquire the 1.7B CustomVoice (CUDA BF16) model

The official Qwen3-TTS weights are distributed via the Hugging Face model hub and are gated (license/registration required). The repository expects a model directory like `models/1.7b-customvoice-cuda-bf16` containing the model files (weights, `config.json`, tokenizer files).

Known Hugging Face model pages (you must sign in and accept the model license to download):

- https://huggingface.co/Qwen/qwen3-tts-1.7b-customvoice
- https://huggingface.co/Qwen/Qwen3-TTS-1.7B-CustomVoice

If those pages are gated for you, visit the Hugging Face model page and follow the instructions to request access or accept the license. After access is granted, use one of the methods below to download the files into `./models/1.7b-customvoice-cuda-bf16`.

Recommended: use the `huggingface_hub` snapshot downloader (reliable for full repo snapshots):

```powershell
# 1) Install the client
python -m pip install --upgrade huggingface-hub

# 2) Login interactively (opens browser)
huggingface-cli login

# 3) Download the entire model repository into the models folder
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id='Qwen/qwen3-tts-1.7b-customvoice', local_dir='models/1.7b-customvoice-cuda-bf16')
print('Downloaded to models/1.7b-customvoice-cuda-bf16')
PY
```

Alternative: `git` + Git LFS (works if you have `git lfs` installed and are authenticated):

```powershell
# Install LFS if needed
git lfs install

# Clone the model repo into the models folder (requires HF auth for gated repos)
git clone https://huggingface.co/Qwen/qwen3-tts-1.7b-customvoice models/1.7b-customvoice-cuda-bf16
```

If the repo is gated and `git clone` fails, either log in with `huggingface-cli login` first, or use a short-lived token in the URL (avoid pasting tokens in shared terminals):

```powershell
# Not recommended to paste tokens in shared shells — use local login instead.
git clone https://<YOUR_HF_TOKEN>@huggingface.co/Qwen/qwen3-tts-1.7b-customvoice models/1.7b-customvoice-cuda-bf16
```

Quick verification (after download): ensure the model directory contains `config.json`, tokenizer files, and one or more weight files such as `pytorch_model.bin`, `model.safetensors`, or vendor-specific files. Example:

```powershell
ls models\1.7b-customvoice-cuda-bf16
# should show config.json, tokenizer.json/vocab, and model weight files
```

Notes about BF16 / CUDA variant:
- The HF model repo may contain weights in different formats (FP32/FP16/BF16) or include conversion scripts. Look for filenames or README entries indicating `bf16` or `cuda` in their name.
- If the model on the hub is only FP32/FP16, the `qwen3-tts-rs` code may support loading and converting to BF16 on GPU, but check the model README and the repo's docs.

If you want, I can attempt to download the model here — but I cannot use your Hugging Face credentials. If you provide a PAT as an environment variable in the terminal (do not paste it into chat), I can run the above `snapshot_download` command locally; otherwise follow the steps above on your machine.

## 3 — Install prerequisites

- Rust toolchain: https://rustup.rs
- CUDA toolkit matching your GPU/driver
- (Optional) `cmake`, `pkg-config`, `git-lfs` if repo uses LFS

On Windows (PowerShell):

```powershell
# Install rustup if not installed (visit rustup.rs manually if needed)
# Install cmake via choco if you use Chocolatey
choco install cmake -y
choco install git-lfs -y
git lfs install
```

## 4 — Build the project (CUDA BF16 target)

The repository is Rust-based with optional CUDA/ONNX/CUDNN backends. Use `cargo build --release` and any feature flags the repo requires for CUDA BF16. Example:

```powershell
# From repo root
# set RUSTFLAGS or environment vars if required by the repo for CUDA
# Build release
cargo build --release
```

If the project provides a Cargo feature for CUDA (check `Cargo.toml`), enable it:

```powershell
cargo build --release --features cuda
```

If you need to link to local CUDA libraries or provide paths, export them before building. Example:

```powershell
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1'
# Add CUDA lib to PATH for runtime linking if needed
$env:PATH = $env:CUDA_HOME + '\bin;' + $env:PATH
cargo build --release --features cuda
```

## 5 — Example run commands to generate TTS

Replace `--model-dir` and binary names with the actual binary produced by the build and the repo's CLI arguments. Common patterns:

```powershell
# Basic usage (example)
# Binary location: target\release\qwen3-tts-rs or the repo-specific binary name
.
# Example command to synthesize text -> WAV
.
# (Adjust flags according to the repo's README or --help output)
.
# Example placeholders:
.
# Synthesize a single sentence to stdout or file
target\release\qwen3-tts-rs --model-dir ./models/1.7b-customvoice-cuda-bf16 --text "Hello, this is a test." --output out.wav --dtype bf16 --backend cuda

# Batch input from a text file
target\release\qwen3-tts-rs --model-dir ./models/1.7b-customvoice-cuda-bf16 --input-file batch.txt --output-dir outputs --dtype bf16 --backend cuda

# Stream synthesis to audio device (if supported)
target\release\qwen3-tts-rs --model-dir ./models/1.7b-customvoice-cuda-bf16 --text "Streaming test" --play --dtype bf16 --backend cuda
```

If the repository uses a different binary name or subcommand (for example `qwen-tts` or `tts-server`), run the help to view CLI flags:

```powershell
# show help
target\release\qwen3-tts-rs --help
# or
cargo run --release -- --help
```

## 6 — Troubleshooting notes

- If you hit missing symbol/linker errors, ensure the CUDA toolkit version matches and that library paths are visible at build and runtime.
- If the model is in FP16/BF16 format and the repo expects a certain dtype, pass the right `--dtype` flag.
- Check `Cargo.toml` and README in the cloned repo for repo-specific steps and feature flags.

## 7 — Security & licensing

- Verify licensing for both code and model weights before using or redistributing.

## 8 — Example minimal steps (copy-paste)

```powershell
# Clone
git clone https://github.com/TrevorS/qwen3-tts-rs.git
cd qwen3-tts-rs

# Prepare models (follow provider to download and extract into ./models/1.7b-customvoice-cuda-bf16)
mkdir models
# (download & extract model here)

# Build
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1'
$env:PATH = $env:CUDA_HOME + '\bin;' + $env:PATH
cargo build --release --features cuda

# Run (adjust binary name/flags per repo)
target\release\qwen3-tts-rs --model-dir ./models/1.7b-customvoice-cuda-bf16 --text "Hello world" --output out.wav --dtype bf16 --backend cuda
```

---

If you want, I can:
- Inspect the cloned repo here and tailor exact build flags and example commands based on its actual `Cargo.toml` and README.
- Attempt a local build in this workspace (if you want me to and model files are available locally).

Tell me which you prefer and I will proceed.