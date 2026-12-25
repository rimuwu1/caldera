#!/usr/bin/env python3
"""Exercise the native Mistral 5 CLI with pack metadata only, without a GPU or weights."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_file import ModelWriter  # noqa: E402


def main():
    engine = sys.argv[1]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    cases = [
        (["--kv", "int8", "--spec", "0", "--help"], 0, ""),
        (["--kv", "fp8", "--spec", "4", "--help"], 0, ""),
        (["--kv", "bogus"], 2, "--kv bogus: invalid value"),
        (["--spec", "oops", "--help"], 2, "--spec needs an integer within range"),
        (["--spec", "-1", "--help"], 2, "--spec needs a nonnegative integer"),
    ]
    failures = []
    with tempfile.TemporaryDirectory() as td:
        pack = str(Path(td) / "mistral5.basalt")
        writer = ModelWriter(pack)
        writer.add_bytes("meta", b'{"arch":"mistral5","gguf_kv":{"general.architecture":"mistral5"}}')
        writer.close()
        base = [engine, "--model", pack, "--gpu", "0", "--max-context", "4096", "--max-running", "1", "--serve"]
        for flags, status, diagnostic in cases:
            result = subprocess.run(base + flags, env=env, capture_output=True, text=True, timeout=10)
            if result.returncode != status or diagnostic not in result.stderr:
                failures.append(f"{' '.join(flags)}: exit={result.returncode}, stderr={result.stderr[:300]!r}")
    for failure in failures:
        print("FAIL:", failure)
    print("mistral5_cli_flags_test: " + (f"FAILED: {len(failures)}" if failures else "all passed"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
