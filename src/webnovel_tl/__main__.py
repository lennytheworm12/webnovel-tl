"""Module execution entrypoint for `python -m webnovel_tl`."""

import sys

from webnovel_tl.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
