"""Prepare the Mars rover datasets before launching the desktop interface."""

import subprocess
import sys
from pathlib import Path

from mars_rover_ui import launch_ui


def main():
    project_folder = Path(__file__).resolve().parent
    fetch_file = project_folder / "fetch.py"

    print("Loading Mars rover data...", flush=True)

    result = subprocess.run(
        [sys.executable, str(fetch_file)],
        cwd=project_folder,
        check=False,
    )

    if result.returncode == 0:
        print("Mars rover data is ready.")
    else:
        print("Warning: Data fetch failed.")
        print("Attempting to launch UI with existing data.")

    print("Launching Mars Rover UI...", flush=True)
    launch_ui()


if __name__ == "__main__":
    main()
