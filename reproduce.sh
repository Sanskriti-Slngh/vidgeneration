#!/bin/zsh
# Everything from public data, in order. About 5 GB of downloads and 30 minutes on a laptop CPU. The eye labels (results/audit*_labels.csv) are inputs.
set -e; cd "$(dirname "$0")"; [ -d .venv ] || { uv venv -q --python 3.12 .venv; uv pip install -q --python .venv/bin/python -r requirements.txt; }
P=.venv/bin/python; B=https://raw.githubusercontent.com/google-deepmind/physics-IQ-benchmark/main/descriptions; mkdir -p data/meta results figures/sheets
[ -f data/meta/physiq_data.yaml ] || curl -sSfL $B/data.yaml -o data/meta/physiq_data.yaml
[ -f data/meta/videophy2_test.csv ] || curl -sSfL https://huggingface.co/datasets/videophysics/videophy2_test/resolve/main/videophy2_test.csv -o data/meta/videophy2_test.csv
$P src/fetch_tables.py; $P src/select_models.py; $P src/prepare.py; $P src/prepare_v1.py; $P src/motion.py; $P src/run_v1.py; $P src/outcomes.py; $P src/audit_sheets.py; $P src/audit_sheets2.py; $P src/audit_compare.py
$P src/analyze.py; $P src/checks.py; $P src/conditioning.py; $P src/final.py; $P -m pytest -q tests
