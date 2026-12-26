"""The privacy check itself must work: a check that never fails protects nothing. Everything here is made up."""

import json
import subprocess

import pytest

from tools.checks.privacy_check import check

# Built from parts, so that this file does not look like private data to the check.
PHONE = "0100" + "7654321"
CHAT = "22/3/2023, 10:00 AM" + " - Someone: hello"


@pytest.fixture
def problems(tmp_path):
    """Puts one file in a new git repository and returns what the check says about it."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    def run(name, text, allow=""):
        (tmp_path / name).write_text(text, encoding="utf-8")
        (tmp_path / ".privacy-allow").write_text(allow, encoding="utf-8")
        subprocess.run(["git", "add", "-A", "-f"], cwd=tmp_path, check=True)

        return check(tmp_path)

    return run


def notebook(outputs):
    return json.dumps({"cells": [{"cell_type": "code", "source": [], "outputs": outputs}]})


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("chats.json", "[]"),
        ("export.csv", "a,b"),
        ("model.safetensors", "x"),
        ("notes.md", CHAT),
        ("notes.md", f"call {PHONE}"),
        ("notes.md", "call 0100 " + "765 4321"),
        ("notes.md", "call +20 100-" + "765-4321"),
        ("notes.md", "call " + PHONE.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))),
        ("train.ipynb", notebook([{"text": "a reply"}])),
    ],
)
def test_private_looking_files_are_refused(problems, name, text):
    assert len(problems(name, text)) == 1


def test_normal_files_pass(problems):
    assert problems("notes.md", "Version 3.11, 25/12/2026, call 01012345678.") == []
    assert problems("train.ipynb", notebook([])) == []


def test_allowed_data_passes_but_a_phone_number_in_it_does_not(problems):
    assert problems("public.json", "[]", allow="public.json") == []
    assert len(problems("public.json", f'["{PHONE}"]', allow="public.json")) == 1


@pytest.mark.parametrize(
    "name", [".env", "private_names.txt", "WhatsApp Chat with Someone.txt", "scorecard_votes_private.csv"]
)
def test_private_files_are_refused_even_when_allowed(problems, name):
    assert len(problems(name, "x", allow="*")) == 1


def test_the_public_log_never_shows_the_text(problems):
    assert PHONE not in "".join(problems("notes.md", f"call {PHONE}"))
