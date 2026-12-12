"""Git SHA and package versions recorded next to every output."""

import subprocess
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version


def git_sha() -> str:
    """Return the current commit, or `unknown` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return out.stdout.strip()


def tracked_files_clean() -> bool:
    """True when no tracked file differs from HEAD; False outside a checkout.

    Untracked files are ignored, so previous outputs lying in `results/` do not
    mark a run as dirty.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return not out.stdout.strip()


def package_versions(names: Iterable[str]) -> dict[str, str]:
    """Map each distribution name to its installed version, or `not installed`."""
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions
