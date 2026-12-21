#!/bin/zsh
# one clip: model runs, then decoding, never both at once
cd "${0:A:h}/.."; caffeinate -dims ../.venv/bin/python -I src/run.py $1 > log_run_$1.txt 2>&1 && caffeinate -dims ../.venv/bin/python -I src/decode.py $1 > log_decode_$1.txt 2>&1; echo "exit $? $(date)"; tail -2 log_run_$1.txt log_decode_$1.txt
