#!/usr/bin/env bash

set -euo pipefail

model="${1:-uhdm}"
mkdir -p pretrain_model

case "$model" in
  uhdm)
    gdown 1HT_ubcAYRqzFIJ46XuPhrulJk2YFBIEl \
      -O pretrain_model/uhdm_checkpoint.pth
    ;;
  uhdm-large)
    gdown 1PyCLCytsu4F8gEk_04a8Qs7pcsHazAie \
      -O pretrain_model/uhdm_large_checkpoint.pth
    ;;
  *)
    echo "Usage: $0 [uhdm|uhdm-large]" >&2
    exit 2
    ;;
esac
