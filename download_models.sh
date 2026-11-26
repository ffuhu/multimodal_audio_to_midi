#!/bin/bash
# Download the code and weights the five models need, pinned to the exact versions we used. Safe to run again.
# Transkun and the Kong/Edwards inference code come from pip (pyproject.toml); this script gets the rest.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p checkpoints third_party

# Download $2 to $1 unless it is already there, then check its MD5.
get() {
  [ -f "$1" ] || curl -L --fail -o "$1" "$2"
  echo "$3  $1" | md5sum -c -
}

# Kong et al. 2021 (ByteDance), note + pedal model. Zenodo record 4034264.
get checkpoints/kong_note_pedal.pth \
  "https://zenodo.org/records/4034264/files/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth?download=1" \
  22b961b77c1878239fec963362097045

# Edwards et al. 2024, Kong's architecture trained with augmentation. Zenodo record 10610212.
get checkpoints/edwards_aug.pth \
  "https://zenodo.org/records/10610212/files/high_resolution_MAESTRO_augmentations.pth?download=1" \
  cd449c03d690e97dfe5d7c311ac8fa8c

# hFT-Transformer (Toyama et al. 2023): code at a fixed commit, weights from the authors' GitHub release.
if [ ! -d third_party/hFT-Transformer ]; then
  git clone https://github.com/sony/hFT-Transformer.git third_party/hFT-Transformer
  git -C third_party/hFT-Transformer checkout 226992b071b379b29232cd3df99c9b263cc8c312
fi
get checkpoints/hft_checkpoint.zip \
  https://github.com/sony/hFT-Transformer/releases/download/ismir2023/checkpoint.zip \
  7369c8ea0e54d559133b4f5d623ff261
[ -d checkpoints/hft/checkpoint ] || unzip -q checkpoints/hft_checkpoint.zip -d checkpoints/hft

# YourMT3+ (Chang et al. 2024): the authors' Hugging Face demo at a fixed commit. We skip Git LFS and
# download only the one checkpoint we use (560 MB), checked against its LFS SHA-256.
Y=third_party/YourMT3_space
CKPT=$Y/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt
COMMIT=5e66c1ea173a8186e0d20432b841d3180cc015b5
if [ ! -d $Y ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/spaces/mimbres/YourMT3 $Y
  git -C $Y checkout $COMMIT
fi
if ! echo "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25  $CKPT" | sha256sum -c --status -; then
  curl -L --fail -o $CKPT "https://huggingface.co/spaces/mimbres/YourMT3/resolve/$COMMIT/${CKPT#$Y/}"
  echo "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25  $CKPT" | sha256sum -c -
fi

echo "All models ready."
