#!/bin/zsh
# Block until no other memory-heavy job is running on this 16 GB Mac (another session's harvest.run job and
# the ollama model runner it uses take ~7.5 GB; training next to them thrashes swap). Two clear checks in a row.
# The ollama pattern is anchored to the program itself, so shells that merely mention it do not match.
busy() { pgrep -f 'harvest[.]run' >/dev/null || pgrep -f '^[^ ]*ollama runner' >/dev/null }
while true; do
  if ! busy; then
    sleep 5
    busy || break
  fi
  sleep 10
done
echo "memory clear at $(date)"
