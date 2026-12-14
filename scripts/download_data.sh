#!/usr/bin/env bash
# Download the Yoochoose dataset (RecSys Challenge 2015) from Zenodo.
# Raw data is large (~1.4 GB uncompressed) and is gitignored - never commit it.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/raw

curl -L -C - "https://zenodo.org/records/7412233/files/yoochoose-clicks.dat.zip?download=1" -o data/raw/yoochoose-clicks.dat.zip
curl -L -C - "https://zenodo.org/records/7412233/files/yoochoose-buys.dat.zip?download=1" -o data/raw/yoochoose-buys.dat.zip

cd data/raw
unzip -o yoochoose-clicks.dat.zip
unzip -o yoochoose-buys.dat.zip
echo "done: data/raw/yoochoose-clicks.dat"
