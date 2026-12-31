# Project tools

Shared by every chapter. Run them from the repository root.

| Tool | What it does |
|---|---|
| `check_private_names.py` | Scans files and folders, **including notebook outputs**, for the real names in `private_names.txt`. Exit code 1 if any are found. |
| `chat_twin.py` | Chats with the Twin in Ollama through the reply filter: `python tools/chat_twin.py --names ~/private_names.txt`. `ollama run` has no filter, so don't use it to show the Twin to anyone. It also finds names in another spelling (hamza, `ة`/`ه`, `ى`/`ي`), sends the last 4 messages, tries again when a reply talks to a girl (`girl_check.py`; off with `--allow-girl`), and doesn't start without a names list. |
| `chat_page.py` | The same chat as a page in the browser: `python tools/chat_page.py --names ~/private_names.txt`. Only this computer can reach it, it keeps the chat in memory only, and it stops a few minutes after the page is closed. |
| `people_guard.py` | Finds lists of people and full names without a private list. The same code as the live API's `name_guard.py` (a test checks this). |
| `private_names_lib.py` | The matching rules used everywhere (the evaluation notebook embeds the same logic): whole-word matching with the attached prefixes و / ب / ل (or a joined يا), so a short name never matches inside a longer everyday word. |
| `check_notebook_order.py` | Walks a notebook's code cells in top-to-bottom execution order and flags any name used before a cell defines it. This is the kind of bug that only shows up on a fresh run. |
| `reply_filter.py` | The output filter for generated replies: removes redaction placeholders (`[NAME]`, and the `يا` before it), rejects private names, long numbers and loops, generates again, and after a few tries answers with a natural deflection. Standard library only; notebooks embed it unchanged (their tests check this). Tests: `python -m unittest discover -s tools/tests` |
| `girl_check.py` | Finds replies that talk to a girl (`عاوزه`, `ابعتي`), and tries again within the filter's tries. If every try does it, the last safe one is shown. Turn it off in the API with `TWIN_AVOID_GIRL=false`. |

## Before every push
```bash
python tools/check_private_names.py --names ~/private_names.txt .
python tools/check_notebook_order.py */notebooks/*.ipynb
```
To run the name scan automatically, save this as `.git/hooks/pre-push` and `chmod +x` it:
```bash
#!/bin/sh
python tools/check_private_names.py --names ~/private_names.txt . || exit 1
```

`private_names.txt` itself (real names, one per line, `#` for comments) lives only on your machine and at `MyDrive/ahmed_twin/private_names.txt`. It is never committed.
