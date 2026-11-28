"""Entry point: `python -m reqmind ...` or the `reqmind` console script."""

import sys


def _force_utf8_console() -> None:
    # Windows consoles often default to cp866/cp1251; Russian output must not crash.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    _force_utf8_console()
    from reqmind.cli import app

    app()


if __name__ == "__main__":
    main()
