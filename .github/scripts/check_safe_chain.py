"""Open a GitHub issue when a newer Aikido safe-chain release than the one pinned in ci.yml exists.

ci.yml installs safe-chain from a pinned release URL checked against the installer's sha256,
the way safe-chain's README recommends. Dependabot can't update that pin, so
.github/workflows/safe-chain-update.yml runs this weekly. The pin itself is bumped by hand in a PR.

Each run:
- picks the newest stable X.Y.Z release that is at least MIN_AGE_DAYS old, like the Dependabot
  cooldown in .github/dependabot.yml, so a fresh release never hides an older one that is ready;
- if it is newer than the pin, opens one tracking issue for it (label "safe-chain-update") with
  the installer sha256 from the release asset digest, unless an issue with that title already
  exists, open or closed (closing it is how a maintainer skips a version);
- closes open tracking issues for versions at or below the pin as done, and the ones a newer
  tracking issue replaces as superseded.

The digest is used only from immutable releases, whose assets can't be replaced after publishing.
Standard library only; nothing from the release is downloaded or run.

    python3 .github/scripts/check_safe_chain.py             # needs GITHUB_TOKEN and GITHUB_REPOSITORY
    python3 .github/scripts/check_safe_chain.py --dry-run   # read only: print what it would do
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UPSTREAM = "AikidoSec/safe-chain"
INSTALLER = "install-safe-chain.sh"
LABEL = "safe-chain-update"
MIN_AGE_DAYS = 3
CI_YML = Path(__file__).resolve().parents[1] / "workflows" / "ci.yml"
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
PIN_RE = re.compile(r"releases/download/(\d+\.\d+\.\d+)/" + re.escape(INSTALLER))
DIGEST_RE = re.compile(r"^sha256:([0-9a-f]{64})$")
TITLE_PREFIX = "Update Aikido safe-chain to "
TITLE_RE = re.compile(r"^" + re.escape(TITLE_PREFIX) + r"(\d+\.\d+\.\d+)$")


def api(method: str, path: str, body: dict | None = None) -> Any:
    req = urllib.request.Request(
        f"https://api.github.com/{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    return json.loads(data) if data else None


def version_key(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def pinned_version() -> str:
    found = set(PIN_RE.findall(CI_YML.read_text(encoding="utf-8")))
    if len(found) != 1:
        sys.exit(f"expected exactly one safe-chain pin in {CI_YML}, found {sorted(found)}")
    return found.pop()


def age_days(release: dict, now: datetime) -> float:
    published = datetime.fromisoformat(release["published_at"].replace("Z", "+00:00"))
    return (now - published).total_seconds() / 86400


def pick_release(releases: list[dict], pinned: str, now: datetime) -> tuple[dict | None, list[dict]]:
    """Return the newest stable release newer than the pin that is old enough, and the newer
    ones still waiting out MIN_AGE_DAYS."""
    newer = sorted(
        (r for r in releases
         if not r.get("draft") and not r.get("prerelease") and r.get("published_at")
         and VERSION_RE.match(r.get("tag_name", ""))
         and version_key(r["tag_name"]) > version_key(pinned)),
        key=lambda r: version_key(r["tag_name"]), reverse=True)
    waiting = [r for r in newer if age_days(r, now) < MIN_AGE_DAYS]
    ready = next((r for r in newer if age_days(r, now) >= MIN_AGE_DAYS), None)
    return ready, waiting


def installer_sha256(release: dict) -> str:
    tag = release["tag_name"]
    if release.get("immutable") is not True:
        sys.exit(f"release {tag} is not immutable, so its installer could still be replaced; check it by hand")
    asset = next((a for a in release.get("assets", []) if a.get("name") == INSTALLER), None)
    digest = DIGEST_RE.match((asset or {}).get("digest") or "")
    if not digest:
        sys.exit(f"release {tag} has no {INSTALLER} asset with a sha256 digest")
    return digest.group(1)


def issue_body(pinned: str, latest: str, published: str, sha256: str) -> str:
    return f"""A newer Aikido safe-chain release is available. CI pins `{pinned}` in `.github/workflows/ci.yml`; release `{latest}` was published {published}.

- Release: https://github.com/{UPSTREAM}/releases/tag/{latest}
- Changes: https://github.com/{UPSTREAM}/compare/{pinned}...{latest}
- Installer sha256 (from the asset digest of the immutable GitHub release): `{sha256}`

To update, open a PR that changes the "Install Aikido safe-chain" step in `ci.yml`:
1. In the installer URL, replace `{pinned}` with `{latest}`.
2. Replace the sha256 on the `shasum` line with `{sha256}`.
3. Read the release notes for changes to `--ci`, the uv/pip shims or the minimum package age.
4. Check that the "Check that safe-chain wraps uv" and "Check that safe-chain blocks malware" steps pass on the PR.

Opened by `.github/workflows/safe-chain-update.yml`. It closes this issue once `ci.yml` pins this version or later, or when an issue for a newer release replaces it. Close it yourself to skip this version; it will not be opened again."""


def close_issue(repo: str, number: int, comment: str, reason: str, dry_run: bool) -> None:
    print(f"{'would close' if dry_run else 'closing'} #{number} ({reason}): {comment}")
    if dry_run:
        return
    api("POST", f"repos/{repo}/issues/{number}/comments", {"body": comment})
    api("PATCH", f"repos/{repo}/issues/{number}", {"state": "closed", "state_reason": reason})


def main() -> int:
    dry_run = "--dry-run" in sys.argv[1:]
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not repo and not dry_run:
        sys.exit("GITHUB_REPOSITORY is not set")
    now = datetime.now(timezone.utc)

    pinned = pinned_version()
    releases = api("GET", f"repos/{UPSTREAM}/releases?per_page=30")
    ready, waiting = pick_release(releases, pinned, now)
    print(f"pinned {pinned}")
    for r in waiting:
        print(f"{r['tag_name']} is {age_days(r, now):.1f} days old; waiting until it is {MIN_AGE_DAYS} days old")

    title = body = latest = None
    if ready:
        latest = ready["tag_name"]
        sha256 = installer_sha256(ready)
        title = TITLE_PREFIX + latest
        published = ready["published_at"][:10]
        body = issue_body(pinned, latest, published, sha256)
        print(f"{latest} is ready (published {published}, installer sha256 {sha256})")
    elif not waiting:
        print("up to date")

    if not repo:  # dry run outside Actions: no issue lookups
        if title:
            print(f"would open issue (unless one exists): {title}\n\n{body}")
        return 0

    issues = [i for i in api("GET", f"repos/{repo}/issues?state=all&labels={LABEL}&per_page=100")
              if "pull_request" not in i]
    new_number = None
    if title:
        existing = next((i for i in issues if i["title"] == title), None)
        if existing:
            print(f"{title}: already tracked in #{existing['number']} ({existing['state']})")
        elif dry_run:
            print(f"would open issue: {title}\n\n{body}")
        else:
            try:
                api("POST", f"repos/{repo}/labels", {"name": LABEL, "color": "ededed",
                                                     "description": "New Aikido safe-chain release to pin in CI"})
            except urllib.error.HTTPError as e:
                if e.code != 422:  # 422: the label already exists
                    raise
            new_number = api("POST", f"repos/{repo}/issues",
                             {"title": title, "body": body, "labels": [LABEL]})["number"]
            print(f"opened #{new_number}: {title}")

    for issue in issues:
        m = TITLE_RE.match(issue["title"])
        if issue["state"] != "open" or not m or issue["title"] == title:
            continue
        version = m.group(1)
        if version_key(version) <= version_key(pinned):
            close_issue(repo, issue["number"], f"`ci.yml` now pins safe-chain {pinned}.", "completed", dry_run)
        elif title:
            replaced_by = f"#{new_number}" if new_number else f"the issue for {latest}"
            close_issue(repo, issue["number"], f"Replaced by {replaced_by}.", "not_planned", dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
