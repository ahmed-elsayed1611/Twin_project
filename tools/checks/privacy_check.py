#!/usr/bin/env python3
"""Privacy check for a public repository: stops private data before it reaches GitHub's main branch.

    python tools/checks/privacy_check.py            # run from the repository's root; standard library only

It looks at every file git tracks and fails on:

- data files (JSON, CSV, chats, databases, model weights, ...) that are not listed in `.privacy-allow`;
- file names that are private by definition (.env, private_names.txt, a WhatsApp export);
- notebooks saved with their outputs, the usual way private text leaks;
- lines that look like a WhatsApp export, and Egyptian mobile numbers.

The log is public, so it prints the file, the line number and the reason, never the text it found.
A file in `.privacy-allow` may hold data and chat-like lines, but phone numbers are still refused there.
It cannot know real names. For those, run whatsapp-twin/tools/check_private_names.py on your own computer.
"""

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

ALLOW_FILE = ".privacy-allow"
DATA_SUFFIXES = {
    *(".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".parquet", ".arrow", ".xlsx", ".xls", ".txt"),
    *(".db", ".sqlite", ".sqlite3", ".pkl", ".pickle", ".npy", ".npz", ".zip", ".gz", ".7z", ".rar"),
    *(".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".mp3", ".ogg", ".opus", ".m4a", ".vcf"),
}
PRIVATE_NAMES = ("private_names*.txt", "whatsapp_chat*", "whatsapp chat*", "whatsapp_full_dataset*", ".env", ".env.*")
PRIVATE_NAMES += ("*_private.*",)  # what our notebooks call files with real messages or Twin replies
NOT_PRIVATE = {".env.example"}
# A date, a time, a sender and a colon: "DATE, 10:00 AM - Someone: hi" (Android), "[DATE, 10:00:00 AM] Someone: hi" (iPhone).
CHAT_LINE = re.compile(
    r"^\W*\d{1,4}\W{1,3}\d{1,2}\W{1,3}\d{2,4}[,،]? +\d{1,2}:\d{2}(?::\d{2})?\s*(?:[APap]\.?[Mm]\.?|[صم])?\]?[ -]+[^:]{1,40}: "
)
PHONE = re.compile(r"(?<!\d)(?:\+?20|0)?1[0125]\d{8}(?!\d)")
# The same number with spaces or dashes: 010 1234 5678, +20 10 1234 5678. Here the 0 or +20 is needed.
SPACED_PHONE = re.compile(r"(?<![\w.-])(?:\+20[ -]?|0)1[0125](?:[ -]?\d){8}(?![\w-])")
WESTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
# Made-up numbers that tests may use.
MADE_UP_PHONES = {"1012345678", "1000000000"}


def allowed_patterns(root: Path) -> list[str]:
    path = root / ALLOW_FILE
    if not path.exists():
        return []
    lines = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())

    return [line for line in lines if line]


def check_file(root: Path, name: str, allowed: bool) -> list[str]:
    """Reasons this file must not be published. Each reason has a position, never the text."""
    path = Path(name)
    base = path.name.lower()
    if base not in NOT_PRIVATE and any(fnmatch.fnmatch(base, pattern) for pattern in PRIVATE_NAMES):
        return [f"{name}: private file, it must never be in git"]  # not even with an entry in the allow file
    if path.suffix.lower() == ".lock":
        return []  # package lists: long hashes that look like phone numbers
    if path.suffix.lower() in DATA_SUFFIXES and not allowed:
        return [f"{name}: data file. If everything in it is public, add it to {ALLOW_FILE}"]

    try:
        text = (root / path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
        return []  # an image or another binary file, a submodule, or a broken link

    found = []
    if path.suffix.lower() == ".ipynb":
        try:
            cells = json.loads(text).get("cells", [])
        except json.JSONDecodeError:
            return [f"{name}: this notebook can't be read"]
        found += [f"{name}: cell {i} has saved output, clear it" for i, c in enumerate(cells, 1) if c.get("outputs")]
    for number, line in enumerate(text.splitlines(), 1):
        if CHAT_LINE.search(line) and not allowed:
            found.append(f"{name}:{number}: looks like a line of a WhatsApp chat")
        line = line.translate(WESTERN_DIGITS)
        phones = PHONE.findall(line) + [re.sub(r"\D", "", phone) for phone in SPACED_PHONE.findall(line)]
        if any(phone[-10:] not in MADE_UP_PHONES for phone in phones):
            found.append(f"{name}:{number}: looks like a phone number")

    return found


def check(root: Path) -> list[str]:
    output = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True).stdout
    patterns = allowed_patterns(root)
    found = []
    for name in filter(None, output.split("\0")):
        found += check_file(root, name, any(fnmatch.fnmatch(name, pattern) for pattern in patterns))

    return found


def main() -> int:
    found = check(Path.cwd())
    for reason in found:
        print(f"PRIVACY  {reason}")
    print(f"Privacy check: {len(found)} problem(s).")

    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
