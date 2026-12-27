#!/usr/bin/env python3
"""Fails when a change adds a package with a known security hole that the main branch does not already have.

    python tools/checks/new_vulnerabilities.py --project deploy/vercel --base origin/main

`--project` is a folder with pyproject.toml and uv.lock. Holes that main already has are counted and reported, but
don't fail the check: otherwise a hole published overnight would block a change that has nothing to do with it.
Needs `uv` and `pip-audit` (free, no key; it asks PyPI's public list of known holes).
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILES = ("pyproject.toml", "uv.lock")


def audit(project: Path) -> set[tuple[str, str]]:
    """(package, id of the hole) for every known hole in the locked packages."""
    with tempfile.TemporaryDirectory() as folder:
        requirements = Path(folder) / "requirements.txt"
        export = ["uv", "export", "--quiet", "--frozen", "--no-hashes", "--no-emit-project", "--no-dev"]
        subprocess.run([*export, "--project", str(project), "-o", str(requirements)], check=True)
        result = subprocess.run(
            [
                "pip-audit",
                "-r",
                str(requirements),
                "--no-deps",
                "--disable-pip",
                "-f",
                "json",
                "--progress-spinner=off",
            ],
            capture_output=True,
            text=True,
        )
    # pip-audit exits with 1 both when it finds holes and when it breaks; only a real report has JSON.
    try:
        packages = json.loads(result.stdout)["dependencies"]
    except (json.JSONDecodeError, KeyError):
        raise SystemExit(f"pip-audit did not finish:\n{result.stderr}") from None

    return {(package["name"], hole["id"]) for package in packages for hole in package.get("vulns", [])}


def audit_base(ref: str, project: Path) -> set[tuple[str, str]] | None:
    """The same for the main branch, or None when this project is new there."""
    with tempfile.TemporaryDirectory() as folder:
        for name in FILES:
            shown = subprocess.run(["git", "show", f"{ref}:{(project / name).as_posix()}"], capture_output=True)
            if shown.returncode:
                return None
            (Path(folder) / name).write_bytes(shown.stdout)

        return audit(Path(folder))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--base", required=True, help="git ref to compare with, such as origin/main")
    args = parser.parse_args()
    # Without this, a wrong ref would look like "new project" and nothing would be compared.
    subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{args.base}^{{commit}}"], check=True)

    with ThreadPoolExecutor() as pool:
        head_job, base_job = pool.submit(audit, args.project), pool.submit(audit_base, args.base, args.project)
        head, base = head_job.result(), base_job.result()

    if base is None:
        print(f"{args.project} is new, so there is nothing to compare with.")
        base = set()
    print(f"On {args.base}: {len(base)} known hole(s) in {len({name for name, _ in base})} package(s).")
    print(f"Fixed by this change: {len(base - head)}.")
    new = sorted(head - base)
    for name, hole in new:
        print(f"NEW  {name}: {hole}")
    print(f"Added by this change: {len(new)}.")

    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
