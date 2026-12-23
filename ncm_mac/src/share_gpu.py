"""Share a 16 GB Mac with another session's ollama jobs (~7.5 GB): long runs call should_yield() now and then
and, if an ollama model runner has appeared, save their state and exit with YIELD (the queue waits for the
memory to clear and restarts them; see runs/lib.sh)."""
import subprocess

YIELD = 75


def should_yield():
    return subprocess.run(["pgrep", "-f", "^[^ ]*ollama runner"], stdout=subprocess.DEVNULL).returncode == 0
