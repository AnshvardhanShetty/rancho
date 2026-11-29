"""Read and write saved model records and locate reuse count files."""

# Look up reuse counts by their current or original archive filenames.

import json
from pathlib import Path


def read_json(path):
    """Load a JSON record."""
    return json.loads(Path(path).read_text())


def find_training_file(directory, filename, archived_filename):
    """Find the readable filename or its original archive name."""
    path = directory / filename
    return path if path.exists() else directory / archived_filename


def write_json(path, value, exclusive=False):
    """Save a JSON record and optionally require a new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w") as json_file:
        json.dump(value, json_file)
