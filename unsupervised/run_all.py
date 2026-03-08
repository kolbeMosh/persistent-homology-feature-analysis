"""Run all unsupervised experiments sequentially.

Discovers experiment subdirectories by numeric prefix and runs each one.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

UNSUPERVISED_DIR = PROJECT_ROOT / "unsupervised"


def discover_experiments():
    """Find all experiment directories sorted by numeric prefix."""
    dirs = sorted([
        d for d in UNSUPERVISED_DIR.iterdir()
        if d.is_dir() and d.name[0].isdigit()
    ])
    return dirs


def run_experiment(experiment_dir):
    """Import and run a single experiment module."""
    module_path = experiment_dir / "experiment.py"
    if not module_path.exists():
        print(f"  [SKIP] {experiment_dir.name}: no experiment.py found")
        return

    spec = importlib.util.spec_from_file_location(
        f"experiment_{experiment_dir.name}", str(module_path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "run_experiment"):
        module.run_experiment()
    elif hasattr(module, "run"):
        module.run()
    else:
        print(f"  [WARN] {experiment_dir.name}: no run_experiment() found")


def main():
    experiments = discover_experiments()
    print(f"Found {len(experiments)} unsupervised experiments.\n")

    for exp_dir in experiments:
        print(f"--- {exp_dir.name} ---")
        try:
            run_experiment(exp_dir)
        except Exception as e:
            print(f"  [ERROR] {exp_dir.name}: {e}\n")

    print("All unsupervised experiments complete.")


if __name__ == "__main__":
    main()
