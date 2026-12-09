import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
RESET_TARGETS = (
    Path('weights'),
    Path('checkpoints') / 'dqn',
)


def _is_link_or_junction(path):
    if path.is_symlink():
        return True
    is_junction = getattr(path, 'is_junction', None)
    return bool(is_junction and is_junction())


def collect_progress_files(root=PROJECT_ROOT):
    root = Path(root).resolve()
    files = []
    for relative_target in RESET_TARGETS:
        target = root / relative_target
        if _is_link_or_junction(target):
            raise ValueError(f"Refusing to follow linked reset target: {target}")
        if not target.exists():
            continue
        if not target.is_dir():
            raise ValueError(f"Reset target is not a directory: {target}")

        for current_directory, directories, filenames in os.walk(
            target, followlinks=False
        ):
            current_path = Path(current_directory)
            linked_directories = [
                name
                for name in directories
                if _is_link_or_junction(current_path / name)
            ]
            if linked_directories:
                linked_paths = ', '.join(
                    str(current_path / name) for name in linked_directories
                )
                raise ValueError(
                    f"Refusing to traverse linked paths under reset target: "
                    f"{linked_paths}"
                )
            files.extend(current_path / name for name in filenames)
    return sorted(files, key=lambda path: str(path).casefold())


def reset_progress_files(files):
    removed = []
    for path in files:
        path = Path(path)
        if not path.is_file() and not path.is_symlink():
            raise FileNotFoundError(f"Expected a progress file, found: {path}")
        path.unlink()
        removed.append(path)
    return removed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Reset genetic-algorithm weights and state-DQN checkpoints. "
            "Logs and pixel-DQN checkpoints are left untouched."
        )
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='List files that would be removed without deleting them.',
    )
    parser.add_argument(
        '--yes',
        action='store_true',
        help='Delete listed files without an interactive confirmation.',
    )
    args = parser.parse_args(argv)

    files = collect_progress_files()
    if not files:
        print("No selected progress files were found.")
        return 0

    print("The following progress files will be removed:")
    for path in files:
        print(f"  {path.relative_to(PROJECT_ROOT)}")
    if args.dry_run:
        print(f"Dry run: {len(files)} file(s) would be removed.")
        return 0

    if not args.yes:
        answer = input("Permanently delete these files? [y/N]: ").strip().lower()
        if answer not in ('y', 'yes'):
            print("Reset cancelled.")
            return 0

    removed = reset_progress_files(files)
    print(f"Removed {len(removed)} progress file(s).")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
