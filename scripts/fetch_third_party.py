#!/usr/bin/env python3
"""Fetch pinned third-party SDKs into the git-ignored ``third_party/downloads/`` (ADR-008).

Standard library only. Packages, URLs, versions, and checksums are pinned in the committed
``third_party/manifest.json``:

- First fetch of a package (``sha256`` is null): the archive hash is cross-checked against the
  upstream-published digest when one exists, then recorded in the manifest (commit the change).
- Every later fetch must reproduce the recorded hash, otherwise the script fails loudly and
  does not extract.
- License files found in the extracted tree are recorded with their SHA-256; the ``license``
  name is filled in by a human after reading them (never assumed) and later fetches fail if the
  license files change.

Usage:
    python scripts/fetch_third_party.py              # all packages
    python scripts/fetch_third_party.py embree       # selected packages
    python scripts/fetch_third_party.py --force      # re-download and re-extract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "third_party" / "manifest.json"
DOWNLOADS = ROOT / "third_party" / "downloads"
LICENSE_NAMES = ("license", "licence", "copying", "notice", "third-party-programs")


class FetchError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "rftrace-fetch/1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dest)


def extract(archive: Path, dest: Path, strip: int) -> None:
    """Extract a zip, dropping ``strip`` leading path components; reject unsafe member paths."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = PurePosixPath(info.filename).parts
            if any(p == ".." for p in parts) or info.filename.startswith(("/", "\\")):
                raise FetchError(f"unsafe path in archive: {info.filename!r}")
            parts = parts[strip:]
            if not parts:
                continue
            target = dest.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def license_files(tree: Path) -> dict[str, str]:
    """License-like files anywhere in the tree, relative POSIX path -> SHA-256."""
    found = {}
    for path in sorted(tree.rglob("*")):
        rel = path.relative_to(tree)
        if path.is_file() and path.name.lower().startswith(LICENSE_NAMES):
            found[rel.as_posix()] = sha256_file(path)
    return found


def fetch(name: str, pkg: dict, force: bool) -> bool:
    """Fetch/verify/extract one package. Returns True if the manifest was updated."""
    print(f"[{name}] {pkg['version']}")
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOADS / pkg["archive"]
    if force or not archive.is_file():
        download(pkg["url"], archive)
    digest = sha256_file(archive)
    print(f"  sha256 {digest}")

    updated = False
    if pkg.get("sha256"):
        if digest != pkg["sha256"]:
            raise FetchError(
                f"{name}: SHA-256 mismatch for {archive.name}\n"
                f"  expected {pkg['sha256']}\n  actual   {digest}\n"
                "Refusing to extract. Investigate before changing the manifest."
            )
    else:
        upstream = pkg.get("upstream_sha256")
        if upstream and digest != upstream:
            raise FetchError(f"{name}: hash {digest} != upstream-published {upstream}")
        pkg["sha256"] = digest
        updated = True
        print(
            "  first fetch: recorded sha256 in manifest" + (" (matches upstream)" * bool(upstream))
        )

    tree = DOWNLOADS / pkg["extract_dir"]
    strip = int(pkg.get("strip_components", 0))
    stamp, stamp_text = tree / ".rftrace-extracted", f"{digest} strip={strip}\n"
    if force or not stamp.is_file() or stamp.read_text() != stamp_text:
        print(f"  extracting -> {tree.relative_to(ROOT)}")
        extract(archive, tree, strip)
        stamp.write_text(stamp_text)

    lic = license_files(tree)
    if not lic and not pkg.get("license"):
        raise FetchError(f"{name}: no license file found in {tree} and no pre-verified license set")
    if pkg.get("license_files") is None:
        pkg["license_files"] = lic
        updated = True
    elif pkg["license_files"] != lic:
        raise FetchError(f"{name}: license files changed: {pkg['license_files']} -> {lic}")
    for rel in lic:
        print(f"  license file: {rel}")
    if not pkg.get("license"):
        print("  NOTE: 'license' is unset in the manifest; read the license file(s) and record it.")
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("packages", nargs="*", help="package names (default: all)")
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    packages = manifest["packages"]
    names = args.packages or list(packages)
    unknown = sorted(set(names) - set(packages))
    if unknown:
        parser.error(f"unknown package(s): {', '.join(unknown)}")

    updated = False
    try:
        for name in names:
            updated |= fetch(name, packages[name], args.force)
    except (FetchError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if updated:
            text = json.dumps(manifest, indent=2) + "\n"
            MANIFEST.write_text(text, encoding="utf-8", newline="\n")
            print(f"manifest updated: {MANIFEST.relative_to(ROOT)} (review and commit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
