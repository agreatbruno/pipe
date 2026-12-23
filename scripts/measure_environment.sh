#!/usr/bin/env bash
set -u
OUT="${1:-logs/environment-$(date -u +%Y%m%dT%H%M%SZ).txt}"
mkdir -p "$(dirname "$OUT")"
{
  echo "DATE_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "HOST=$(uname -a)"
  echo
  echo "=== CPU ==="
  lscpu 2>&1 || true
  echo
  echo "=== MEMORY ==="
  free -h 2>&1 || true
  grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo 2>/dev/null || true
  echo
  echo "=== GPU: NVIDIA ==="
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi 2>&1; else echo "nvidia-smi: indisponível"; fi
  echo
  echo "=== GPU: AMD ==="
  if command -v rocminfo >/dev/null 2>&1; then rocminfo 2>&1 | head -100; else echo "rocminfo: indisponível"; fi
  echo
  echo "=== RUST ==="
  rustc --version 2>&1 || true
  cargo --version 2>&1 || true
  echo
  echo "=== PYTHON / PYTORCH ==="
  python3 --version 2>&1 || true
  python3 - <<'PY'
try:
    import torch
    print("torch_version=" + torch.__version__)
    print("torch_cuda_available=" + str(torch.cuda.is_available()))
    print("torch_num_threads=" + str(torch.get_num_threads()))
    print("torch_interop_threads=" + str(torch.get_num_interop_threads()))
    if torch.cuda.is_available():
        print("cuda_device=" + torch.cuda.get_device_name(0))
except Exception as exc:
    print("pytorch_unavailable=" + repr(exc))
PY
  echo
  echo "=== STORAGE ==="
  df -h . 2>&1 || true
} | tee "$OUT"
echo "Ambiente salvo em: $OUT"
