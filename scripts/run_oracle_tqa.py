#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab oracle-tqa` (see `dentab oracle-tqa --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["oracle-tqa", *sys.argv[1:]])
