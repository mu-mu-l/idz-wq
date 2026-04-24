"""Convenience entry point for executing the pytest harness."""

from __future__ import annotations

import sys
import pytest


def main() -> int:
    return pytest.main(["-q", "harness"])


if __name__ == "__main__":
    raise SystemExit(main())

