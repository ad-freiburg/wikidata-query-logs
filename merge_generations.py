import argparse
import json
import shutil
from pathlib import Path

from tqdm import tqdm


def has_questions(path: Path) -> bool:
    """Whether a generation file holds an output with questions."""
    try:
        with path.open() as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    output = (data or {}).get("output") or {}
    return bool(output.get("questions"))


def merge(run_dirs: list[Path], output_dir: Path) -> None:
    """
    Merge the generations of several runs into one directory.

    Runs are given in order of increasing quality. On a collision the later
    run wins, unless that would replace a file with questions by one without.
    """
    chosen: dict[str, tuple[Path, bool]] = {}
    for run_dir in run_dirs:
        files = sorted(run_dir.glob("*.json"))
        replaced = kept = 0
        for path in tqdm(files, desc=run_dir.name):
            answer = has_questions(path)
            prev = chosen.get(path.name)
            if prev is not None:
                if prev[1] and not answer:
                    kept += 1
                    continue
                replaced += 1
            chosen[path.name] = (path, answer)
        print(
            f"{run_dir.name}: {len(files):,} files, replaced {replaced:,}, "
            f"kept {kept:,} earlier files with questions"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (path, _) in tqdm(sorted(chosen.items()), desc="Copying"):
        shutil.copy2(path, output_dir / name)

    answers = sum(answer for _, answer in chosen.values())
    print(f"Merged {len(chosen):,} files into {output_dir}, {answers:,} with questions")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge the generations of several runs, later runs win "
        "unless they would replace a file with questions by one without"
    )
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="+",
        help="Generation directories in order of increasing quality",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to merge the generations into, should be empty",
    )
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"{args.output_dir} is not empty")
    merge(args.run_dirs, args.output_dir)


if __name__ == "__main__":
    main()
