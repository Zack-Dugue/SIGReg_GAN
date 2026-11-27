#!/usr/bin/env bash
# Download the aligned CelebA images and official evaluation split into
# DATA_ROOT/celeba/, the layout expected by the Lightning GAN repository.
set -euo pipefail

if [[ $# -ne 1 || "$1" == "--help" || "$1" == "-h" ]]; then
    echo "Usage: bash download_celeba.sh /writable/path/to/DATA_ROOT" >&2
    echo "Creates DATA_ROOT/celeba/{img_align_celeba/,list_eval_partition.txt}." >&2
    exit 2
fi

for tool in hf unzip; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing '$tool'. For 'hf': python -m pip install --user -U huggingface_hub" >&2
        exit 1
    fi
done

mkdir -p -- "$1"
DATA_ROOT="$(cd -- "$1" && pwd -P)"
CELEBA_DIR="$DATA_ROOT/celeba"
mkdir -p -- "$CELEBA_DIR"
SPLIT_FILE="$CELEBA_DIR/list_eval_partition.txt"
ARCHIVE="$CELEBA_DIR/img_align_celeba.zip"
EXPECTED=202599

image_folder() {
    local candidate
    for candidate in "$CELEBA_DIR/img_align_celeba" \
                     "$CELEBA_DIR/img_align_celeba/img_align_celeba"; do
        if [[ -f "$candidate/000001.jpg" && -f "$candidate/202599.jpg" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

verify_dataset() {
    local folder images partitions
    [[ -f "$SPLIT_FILE" ]] || return 1
    partitions="$(awk 'END { print NR }' "$SPLIT_FILE")"
    [[ "$partitions" -eq "$EXPECTED" ]] || return 1
    folder="$(image_folder)" || return 1
    images="$(find "$folder" -maxdepth 1 -type f -name '*.jpg' | wc -l)"
    [[ "$images" -eq "$EXPECTED" ]]
}

if verify_dataset; then
    echo "CelebA is already complete: $CELEBA_DIR"
    echo "Use --data-dir '$DATA_ROOT' with train.py."
    exit 0
fi

echo "Downloading CelebA into $CELEBA_DIR"
echo "Leave several GB free for the ZIP and extracted images."
hf download Yuehao/celeba list_eval_partition.txt img_align_celeba.zip \
    --repo-type dataset --local-dir "$CELEBA_DIR"

echo "Extracting 202,599 JPEGs; this can take several minutes."
unzip -oq "$ARCHIVE" -d "$CELEBA_DIR"

if ! verify_dataset; then
    echo "Download or extraction incomplete. Check $CELEBA_DIR and rerun this script." >&2
    exit 1
fi

echo "Verified $EXPECTED images and $EXPECTED split entries."
echo "CelebA images: $(image_folder)"
echo "Use --data-dir '$DATA_ROOT' with train.py."
echo "Archive retained at $ARCHIVE; you may delete it after verification to save space."
