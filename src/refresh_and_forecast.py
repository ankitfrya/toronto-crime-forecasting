
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCRIPTS = [
    "src/update_crime_data.py",
    "src/run_forecasting.py"
]


def main():
    print("\n=== TORONTO CRIME FORECASTING PIPELINE ===")

    for script in SCRIPTS:
        print(f"\nRunning: {script}")

        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script)],
            cwd=PROJECT_ROOT,
            check=True
        )

        print(f"Completed: {script}")

    print("\n=== PIPELINE COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
    