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

from release_common import (  # noqa: E402
    MANIFEST_NAME,
    REPO,
    asset_url,
    find_github_token,
    sha256_file,
    tarball_name,
)

DEFAULT_RELEASE_DIR = REPO_ROOT / "artifacts" / "release"
NETWORK_TIMEOUT_SECONDS = 60
API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"
PRIVATE_REPO_HINT = (
    "the repository may be private: set GH_TOKEN or run `gh auth login`, or pass --from-file <tarball>"
)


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


def api_request(url: str, token: str, accept: str) -> urllib.request.Request:
    request = urllib.request.Request(  # noqa: S310
        url,
        headers={"Accept": accept, "X-GitHub-Api-Version": API_VERSION},
    )
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def describe_failure(error: Exception, url: str, authenticated: bool) -> str:
    if isinstance(error, urllib.error.HTTPError) and error.code in (401, 404):
        if authenticated:
            return (
                f"GitHub answered HTTP {error.code} for {url}: the token may lack access "
                "to the repository, or the release or asset does not exist"
            )
        return f"GitHub answered HTTP {error.code} for {url}: {PRIVATE_REPO_HINT}"
    return (
        f"could not download {url}: {error}. Check your internet connection, or pass --from-file <tarball>."
    )


def stream_to_file(
    request: urllib.request.Request | str, url: str, target: Path, authenticated: bool
) -> None:
    try:
        with (
            urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT_SECONDS) as response,  # noqa: S310
            target.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DownloadError(describe_failure(error, url, authenticated)) from error


def read_release(tag: str, token: str) -> dict:
    url = f"{API_ROOT}/repos/{REPO}/releases/tags/{tag}"
    request = api_request(url, token, "application/vnd.github+json")
    try:
        with urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT_SECONDS) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DownloadError(describe_failure(error, url, True)) from error
    except ValueError as error:
        raise DownloadError(f"unreadable release response for {tag}") from error


def find_asset_id(tag: str, token: str) -> int:
    expected = tarball_name(tag)
    for asset in read_release(tag, token).get("assets", []):
        if asset.get("name") == expected:
            return int(asset["id"])
    raise DownloadError(f"release {tag} has no asset named {expected}")


def fetch_tarball(url: str, target: Path) -> None:
    stream_to_file(url, url, target, authenticated=False)


def fetch_release_asset(tag: str, token: str, target: Path) -> None:
    url = f"{API_ROOT}/repos/{REPO}/releases/assets/{find_asset_id(tag, token)}"
    request = api_request(url, token, "application/octet-stream")
    stream_to_file(request, url, target, authenticated=True)


def download_tarball(tag: str, url: str | None, target: Path) -> None:
    if url:
        fetch_tarball(url, target)
        return
    token = find_github_token()
    if token:
        fetch_release_asset(tag, token, target)
    else:
        fetch_tarball(asset_url(tag), target)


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
                download_tarball(args.tag, args.url, downloaded)
                install(downloaded, args.release_dir, manifest)
    except DownloadError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"model {args.tag} ready in {args.release_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
