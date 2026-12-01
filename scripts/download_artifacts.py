import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from release_common import MANIFEST_NAME, asset_url, sha256_file  # noqa: E402

DEFAULT_RELEASE_DIR = REPO_ROOT / "artifacts" / "release"
NETWORK_TIMEOUT_SECONDS = 60


class DownloadError(RuntimeError):
    pass


def load_committed_manifest(release_dir: Path, tag: str) -> dict:
    path = release_dir / MANIFEST_NAME
    if not path.is_file():
        raise DownloadError(f"{path} not found: the release manifest must be committed in the repo")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("tag") != tag:
        raise DownloadError(f"committed MANIFEST is for {manifest.get('tag')}, not {tag}")
    return manifest


def fetch_tarball(url: str, target: Path) -> None:
    try:
        with (
            urllib.request.urlopen(url, timeout=NETWORK_TIMEOUT_SECONDS) as response,  # noqa: S310
            target.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DownloadError(
            f"could not download {url}: {error}. Check your internet connection, "
            "or pass --from-file <tarball>."
        ) from error


def is_safe_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and "\\" not in name


def extract_listed(tarball: Path, release_dir: Path, names: list[str]) -> None:
    with tarfile.open(tarball, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for member_name in members:
            if not is_safe_member_name(member_name):
                raise DownloadError(f"unsafe path in archive: {member_name}")
        for name in names:
            member = members.get(name)
            if member is None or not member.isfile():
                raise DownloadError(f"{name} is missing from the archive")
            source = archive.extractfile(member)
            if source is None:
                raise DownloadError(f"{name} cannot be read from the archive")
            with source, (release_dir / name).open("wb") as writer:
                shutil.copyfileobj(source, writer)


def verify_files(release_dir: Path, manifest: dict) -> None:
    for entry in manifest["files"]:
        if sha256_file(release_dir / entry["name"]) != entry["sha256"]:
            raise DownloadError(f"checksum mismatch for {entry['name']}")


def install(tarball: Path, release_dir: Path, manifest: dict) -> None:
    names = [entry["name"] for entry in manifest["files"]]
    try:
        extract_listed(tarball, release_dir, names)
        verify_files(release_dir, manifest)
    except (DownloadError, tarfile.TarError, OSError) as error:
        for name in names:
            (release_dir / name).unlink(missing_ok=True)
        if isinstance(error, DownloadError):
            raise
        raise DownloadError(f"cannot unpack archive: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify a released model")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--url")
    parser.add_argument("--from-file", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = load_committed_manifest(args.release_dir, args.tag)
        if args.from_file:
            install(args.from_file, args.release_dir, manifest)
        else:
            with tempfile.TemporaryDirectory() as scratch:
                downloaded = Path(scratch) / "model.tar.gz"
                fetch_tarball(args.url or asset_url(args.tag), downloaded)
                install(downloaded, args.release_dir, manifest)
    except DownloadError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"model {args.tag} ready in {args.release_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
