"""Reject new static-analysis violations while reporting existing ones."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CHECKS = {
    "ruff": ("check", "--output-format", "json", "src", "tests"),
    "mypy": ("--python-version", "3.11", "--output", "json", "src"),
}


def check(tool, args, checkout):
    result = subprocess.run(
        [sys.executable, "-m", tool, *args],
        cwd=checkout,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        raise RuntimeError(f"{tool} exited with status {result.returncode}: {result.stdout}")

    findings = []
    if tool == "ruff":
        for item in json.loads(result.stdout):
            path = Path(item["filename"]).relative_to(checkout).as_posix()
            findings.append(((path, item["code"], item["message"]), item["location"]["row"]))
    else:
        for line in result.stdout.splitlines():
            item = json.loads(line)
            if item["severity"] == "error":
                path = PurePosixPath(item["file"].replace("\\", "/")).as_posix()
                findings.append(((path, item["code"], item["message"]), item["line"]))

    if result.returncode == 1 and not findings:
        raise RuntimeError(f"{tool} failed without structured diagnostics: {result.stdout}")
    return findings


def git(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def compare(base):
    failed = False
    for tool, args in CHECKS.items():
        existing = Counter(key for key, _ in check(tool, args, base)) if base else Counter()
        current = check(tool, args, ROOT)
        new = []
        for key, line in current:
            if existing[key]:
                existing[key] -= 1
            else:
                new.append((key, line))
        print(f"{tool}: {len(current) - len(new)} existing, {len(new)} new")
        for (path, code, message), line in new:
            print(f"{path}:{line}: {code} {message}")
        failed |= bool(new)
    return int(failed)


def main(base_sha):
    if not base_sha or set(base_sha) == {"0"}:
        return compare(None)

    with TemporaryDirectory() as directory:
        baseline = Path(directory).resolve() / "base"
        git("worktree", "add", "--detach", str(baseline), base_sha)
        try:
            return compare(baseline)
        finally:
            git("worktree", "remove", str(baseline))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
