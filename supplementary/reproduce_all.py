"""One-click reproduction of all paper figures and tables.

This script regenerates all main-text and appendix figures/tables from the
included frozen data. No GPU required; runs in ~30 seconds on a laptop.

Usage:
    python reproduce_all.py

Outputs are written to `outputs/` and match the paper's figures/ directory.
"""
import subprocess
import sys
from pathlib import Path

def main():
    code_root = Path(__file__).parent / 'code'
    script = code_root / 'rebuild_figures.py'

    if not script.exists():
        print(f"ERROR: {script} not found")
        sys.exit(1)

    print("Reproducing all figures from frozen data...")
    print(f"Script: {script.name}")
    print(f"Output: {code_root.parent / 'outputs'}\n")

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace'
    )

    if result.returncode == 0:
        print(result.stdout)
        print("\n" + "=" * 70)
        print("SUCCESS: All figures regenerated")
        print(f"Outputs: {code_root.parent / 'outputs'}")
    else:
        print("FAILED:")
        print(result.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
