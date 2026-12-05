"""The terminal loop for the review tool (plan Task 7): one key per decision, no Enter.

    uv run python -m promptshield.v1aux.review_tty
"""

import shutil
import sys
from pathlib import Path

from promptshield.eval import cli

from . import constants as C
from .review import ReviewSession, render


def _read_key() -> str:
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main(argv: list[str] | None = None) -> int:
    p = cli.parser("promptshield.v1aux.review_tty", "Review v1-aux phrases, one key per decision.")
    p.add_argument("--population", type=Path, default=C.REPO / C.POPULATION_FILE)
    p.add_argument("--journal", type=Path, default=C.REPO / C.JOURNAL_FILE)

    def body() -> None:
        args = p.parse_args(argv)
        if not sys.stdin.isatty():
            raise cli.InputError("the review tool needs an interactive terminal (stdin is not a TTY)")
        session = ReviewSession.open(args.population, args.journal)
        if session.stale:
            print(f"note: {session.stale} earlier decisions are stale (text changed) and will be asked again")
        message = None
        while True:
            width = shutil.get_terminal_size().columns
            sys.stdout.write("\x1b[2J\x1b[H" + render(session, width) + (f"\n\n{message}" if message else "") + "\n")
            sys.stdout.flush()
            message = session.press(_read_key())
            if message == "quit":
                break
        p_ = session.progress()
        print(f"saved: {p_['done']}/{p_['total']} decided; journal {args.journal}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
