"""Fail the release if the git tag disagrees with pyproject.toml.

A wheel built from tag v0.2.0 while pyproject still says 0.1.0 produces
`cinegraph-0.1.0-py3-none-any.whl` attached to a release called v0.2.0. Nobody
notices until someone reports a bug against a version that was never built.
Cheap check, and it can only fail before anything is published.

    GITHUB_REF_NAME=v0.1.0 python scripts/check_version.py
"""

from __future__ import annotations

import os
import sys
import tomllib


def main() -> int:
    with open("pyproject.toml", "rb") as fh:
        version = tomllib.load(fh)["project"]["version"]

    tag = os.environ.get("GITHUB_REF_NAME", "")
    if not tag:
        print("::error::GITHUB_REF_NAME is unset - this only runs on a tag build")
        return 1

    expected = tag.removeprefix("v")
    if expected != version:
        print(
            f"::error::tag {tag} does not match pyproject.toml version {version}. "
            f"Bump the version, commit, then re-tag."
        )
        return 1

    print(f"tag {tag} matches pyproject.toml version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
