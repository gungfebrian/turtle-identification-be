#!/usr/bin/env bash
# Move existing Hugging Face / calibrator caches into .data/models (gitignored).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF_SRC="${HOME}/.cache/huggingface"
HF_DST="${ROOT}/.data/models/hf"
CAL_SRC="${ROOT}/.data/calibrators"
CAL_DST="${ROOT}/.data/models/calibrators"

mkdir -p "${HF_DST}/hub" "${HF_DST}/modules/transformers_modules/conservationxlabs" \
  "${ROOT}/.data/models/torch" "${ROOT}/.data/models/cache"

move_and_link() {
  local src="$1"
  local dst="$2"
  if [[ -L "${src}" ]]; then
    echo "skip (already symlink): ${src}"
    return 0
  fi
  if [[ ! -e "${src}" ]]; then
    echo "skip (missing): ${src}"
    return 0
  fi
  if [[ -e "${dst}" ]]; then
    echo "skip (dest exists): ${dst}"
    return 0
  fi
  mkdir -p "$(dirname "${dst}")"
  mv "${src}" "${dst}"
  ln -s "${dst}" "${src}"
  echo "moved ${src} -> ${dst}"
}

move_and_link \
  "${HF_SRC}/hub/models--conservationxlabs--miewid-msv3" \
  "${HF_DST}/hub/models--conservationxlabs--miewid-msv3"
move_and_link \
  "${HF_SRC}/hub/models--BVRA--MegaDescriptor-L-384" \
  "${HF_DST}/hub/models--BVRA--MegaDescriptor-L-384"
move_and_link \
  "${HF_SRC}/hub/models--timm--efficientnetv2_rw_m.agc_in1k" \
  "${HF_DST}/hub/models--timm--efficientnetv2_rw_m.agc_in1k"
move_and_link \
  "${HF_SRC}/modules/transformers_modules/conservationxlabs/miewid_hyphen_msv3" \
  "${HF_DST}/modules/transformers_modules/conservationxlabs/miewid_hyphen_msv3"

if [[ -d "${CAL_SRC}/miewid" && ! -e "${CAL_DST}/miewid" ]]; then
  mkdir -p "${CAL_DST}"
  mv "${CAL_SRC}/miewid" "${CAL_DST}/miewid"
  echo "moved ${CAL_SRC}/miewid -> ${CAL_DST}/miewid"
else
  mkdir -p "${CAL_DST}/miewid"
  echo "calibrators dest ready: ${CAL_DST}/miewid"
fi

echo "--- .data/models ---"
du -sh "${ROOT}/.data/models"/* 2>/dev/null || true
du -sh "${HF_DST}/hub"/models--* 2>/dev/null || true
ls -la "${HF_DST}/hub" || true
