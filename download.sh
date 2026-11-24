#!/usr/bin/env bash
# RSNA Pediatric Bone Age (Kaggle dataset kmader/rsna-bone-age, ~9.3 GB) -> data/
# Needs a Kaggle API key in ~/.kaggle/kaggle.json. Research data: never commit the images.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data
[ -f data/rsna-bone-age.zip ] || kaggle datasets download kmader/rsna-bone-age -p data/
unzip -q -n data/rsna-bone-age.zip -d data/ && rm data/rsna-bone-age.zip
python src/data.py --cache   # 512 px square-padded copies -> data/hands_512/
