import argparse
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from release_common import MANIFEST_NAME, RELEASE_FILES, sha256_file, tarball_name  # noqa: E402

from xcommit_core.version import PREPROCESS_VERSION  # noqa: E402

DEFAULT_RELEASE_DIR = REPO_ROOT / "artifacts" / "release"


class PublishError(RuntimeError):
    pass


def check_run(run_dir: Path) -> dict:
    missing = [name for name in RELEASE_FILES if not (run_dir / name).is_file()]
    if missing:
        raise PublishError(f"run folder {run_dir} is missing: {', '.join(missing)}")
    config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    if config.get("preprocess_version") != PREPROCESS_VERSION:
        raise PublishError(
            f"preprocess_version mismatch: run has {config.get('preprocess_version')}, "
            f"code has {PREPROCESS_VERSION}"
        )
    return config


def reset_release_dir(release_dir: Path) -> None:
    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True)


def build_manifest(release_dir: Path, tag: str, config: dict) -> dict:
    files = [
        {
            "name": name,
            "sha256": sha256_file(release_dir / name),
            "bytes": (release_dir / name).stat().st_size,
        }
        for name in sorted(RELEASE_FILES)
    ]
    return {
        "tag": tag,
        "run_id": config["run_id"],
        "model": config["model"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
    }


def pack_tarball(release_dir: Path, tag: str) -> Path:
    target = release_dir.parent / tarball_name(tag)
    with tarfile.open(target, "w:gz") as archive:
        for name in sorted((*RELEASE_FILES, MANIFEST_NAME)):
            archive.add(release_dir / name, arcname=name)
    return target


def release_notes(config: dict) -> str:
    metrics = config["val_metrics"]
    return (
        f"run {config['run_id']}, model {config['model']}, "
        f"val MAE {metrics['mae_h']:.2f} h, MdAE {metrics['mdae_h']:.2f} h, "
        f"coverage80 {metrics['coverage80']:.3f}"
    )


def release_command(tag: str, tarball: Path, config: dict) -> list[str]:
    return [
        "gh",
        "release",
        "create",
        tag,
        str(tarball),
        "--title",
        f"xCommit model {tag}",
        "--notes",
        release_notes(config),
    ]


def publish(run_dir: Path, tag: str, release_dir: Path) -> tuple[Path, list[str]]:
    config = check_run(run_dir)
    reset_release_dir(release_dir)
    for name in RELEASE_FILES:
        shutil.copy2(run_dir / name, release_dir / name)
    manifest = build_manifest(release_dir, tag, config)
    (release_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tarball = pack_tarball(release_dir, tag)
    return tarball, release_command(tag, tarball, config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack a training run as a model release")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        tarball, command = publish(args.run, args.tag, args.release_dir)
    except PublishError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"manifest: {args.release_dir / MANIFEST_NAME}")
    print(f"tarball: {tarball}")
    print(shlex.join(command))
    if args.dry_run:
        print("dry run: nothing was published")
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
