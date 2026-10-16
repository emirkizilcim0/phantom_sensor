
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TEXT_EXTENSIONS = {".csv", ".txt"}
ARRAY_EXTENSIONS = {".npy", ".npz"}
MAT_EXTENSIONS = {".mat"}
OTHER_EXTENSIONS = {".dat", ".bin", ".gz"}


def inspect_csv(path: Path) -> None:
    print(f"\n  [CSV] {path.name}")
    try:
        df = pd.read_csv(path, nrows=5, low_memory=False)
        print(f"  Columns ({len(df.columns)}): {list(df.columns[:30])}")
        print(f"  Preview shape: {df.shape}")
        print(df.head(2).to_string(index=False, max_cols=10))
    except Exception as exc:
        print(f"  Could not parse CSV: {exc}")


def inspect_numpy(path: Path) -> None:
    print(f"\n  [NumPy] {path.name}")
    try:
        obj = np.load(path, allow_pickle=False)
        if isinstance(obj, np.lib.npyio.NpzFile):
            try:
                for key in obj.files:
                    arr = obj[key]
                    print(
                        f"  {key}: shape={arr.shape}, "
                        f"dtype={arr.dtype}"
                    )
            finally:
                obj.close()
        else:
            print(f"  shape={obj.shape}, dtype={obj.dtype}")
    except ValueError as exc:
        print(f"  Load error (possibly object arrays): {exc}")
    except Exception as exc:
        print(f"  Could not inspect: {exc}")


def inspect_mat(path: Path) -> None:
    print(f"\n  [MAT] {path.name}")
    try:
        from scipy.io import whosmat

        for name, shape, dtype in whosmat(path)[:40]:
            print(f"  {name}: shape={shape}, dtype={dtype}")
    except Exception as exc:
        print(f"  Could not inspect MAT file: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        required=True,
        help="Root folder containing HALOC, Intel and Widar3.0",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=20,
        help="Maximum files inspected per dataset folder",
    )
    args = parser.parse_args()

    root = Path(args.data).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Folder does not exist: {root}")

    print(f"Dataset root: {root}")

    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        print(f"\n{'=' * 70}\nDATASET: {dataset_dir.name}")
        files = sorted(p for p in dataset_dir.rglob("*") if p.is_file())
        print(f"Files found: {len(files)}")

        for path in files[:args.max_files]:
            rel = path.relative_to(dataset_dir)
            print(f"\n{rel} ({path.stat().st_size / 1024:.1f} KB)")

            if path.suffix.lower() in TEXT_EXTENSIONS:
                inspect_csv(path)
            elif path.suffix.lower() in ARRAY_EXTENSIONS:
                inspect_numpy(path)
            elif path.suffix.lower() in MAT_EXTENSIONS:
                inspect_mat(path)
            elif path.suffix.lower() in OTHER_EXTENSIONS:
                print("  Binary/other format; inspect its official parser.")
            else:
                print(f"  File type: {path.suffix or '(no extension)'}")

        if len(files) > args.max_files:
            print(f"\n... {len(files) - args.max_files} more files not inspected")


if __name__ == "__main__":
    main()
