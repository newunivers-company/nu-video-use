"""Safely ingest online media into ``edit/downloads`` with yt-dlp.

The helper intentionally exposes a small, predictable subset of yt-dlp.  It
keeps playlists bounded, refuses local/private-network URLs unless explicitly
allowed, writes source metadata beside the download, and maintains an atomic
provenance manifest for later audits.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

try:
    from transcript_cache import (
        assign_source_ids,
        atomic_write_json,
        portable_path,
        source_fingerprint,
        write_sources_manifest,
    )
except ImportError:
    from helpers.transcript_cache import (
        assign_source_ids,
        atomic_write_json,
        portable_path,
        source_fingerprint,
        write_sources_manifest,
    )


DEFAULT_TEMPLATE = "%(title).120B [%(id)s].%(ext)s"
MAX_FILESIZE_RE = re.compile(r"^[1-9][0-9]*(?:[KMGTP]i?B?|B)?$", re.IGNORECASE)


class IngestError(RuntimeError):
    """An actionable ingest preflight or yt-dlp failure."""


def _is_public_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_global
    except ValueError:
        return False


def validate_url(url: str, *, allow_private_network: bool = False) -> None:
    """Reject schemes, credentials, and private-network destinations.

    DNS is checked before launching yt-dlp.  This is a guardrail rather than a
    network sandbox; redirects and DNS rebinding still need infrastructure-level
    egress controls in hostile environments.
    """
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise IngestError("source URLs must use http:// or https://")
    if parsed.username is not None or parsed.password is not None:
        raise IngestError("credentials embedded in a source URL are not allowed")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise IngestError("source URL has an invalid port") from exc
    if allow_private_network:
        return

    hostname = parsed.hostname.rstrip(".").casefold()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise IngestError("localhost sources require --allow-private-network")

    try:
        direct_ip = ipaddress.ip_address(hostname)
    except ValueError:
        direct_ip = None
    if direct_ip is not None:
        if not direct_ip.is_global:
            raise IngestError("private or non-public source addresses are blocked")
        return

    try:
        answers = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise IngestError(f"could not resolve source host: {hostname}") from exc
    addresses = {answer[4][0] for answer in answers}
    if not addresses or any(not _is_public_address(address) for address in addresses):
        raise IngestError("source host resolves to a private or non-public address")


def validate_options(args: argparse.Namespace) -> None:
    if not 1 <= args.max_height <= 4320:
        raise IngestError("--max-height must be between 1 and 4320")
    if args.start is not None and args.start < 0:
        raise IngestError("--start must be zero or greater")
    if args.end is not None and args.end <= 0:
        raise IngestError("--end must be greater than zero")
    if args.end is not None and args.start is not None and args.end <= args.start:
        raise IngestError("--end must be greater than --start")
    if not 1 <= args.playlist_limit <= 100:
        raise IngestError("--playlist-limit must be between 1 and 100")
    if not MAX_FILESIZE_RE.fullmatch(args.max_filesize):
        raise IngestError("--max-filesize must look like 500M, 2G, or 2048MiB")


def resolve_output_dir(path: Path) -> Path:
    output_dir = path.expanduser().resolve()
    if output_dir == Path(output_dir.anchor) or output_dir == Path.home().resolve():
        raise IngestError("refusing to use a filesystem root or home directory as output")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_command(
    yt_dlp: str,
    urls: list[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    section = None
    if args.start is not None or args.end is not None:
        start = args.start or 0.0
        end = "inf" if args.end is None else f"{args.end:g}"
        section = f"{start:g}-{end}"
    archive_signature = hashlib.sha256(
        f"section={section}|audio={args.audio_only}|height={args.max_height}".encode("utf-8")
    ).hexdigest()[:12]
    output_template = DEFAULT_TEMPLATE
    if section:
        output_template = f"%(title).100B [%(id)s] [section-{section}].%(ext)s"
    command = [
        yt_dlp,
        "--no-progress",
        "--newline",
        "--no-overwrites",
        "--write-info-json",
        "--download-archive",
        str(output_dir / f".download-archive-{archive_signature}.txt"),
        "--max-filesize",
        args.max_filesize,
        "--paths",
        str(output_dir),
        "--output",
        output_template,
        "--print",
        "after_move:%(filepath)s",
    ]
    if args.playlist:
        command.extend(["--yes-playlist", "--playlist-end", str(args.playlist_limit)])
    else:
        command.append("--no-playlist")

    if args.audio_only:
        command.extend(["--format", "ba/b", "--extract-audio", "--audio-format", "m4a"])
    else:
        height = args.max_height
        command.extend([
            "--format",
            f"bv*[height<={height}]+ba/b[height<={height}]/b",
            "--merge-output-format",
            "mp4",
        ])

    if section:
        command.extend([
            "--download-sections",
            f"*{section}",
            "--force-keyframes-at-cuts",
        ])
    command.extend(urls)
    return command


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _manifest_entry(media_path: Path, output_dir: Path) -> dict:
    info_path = media_path.with_suffix(".info.json")
    info = _read_json(info_path)
    return {
        "id": info.get("id"),
        "title": info.get("title"),
        "extractor": info.get("extractor_key") or info.get("extractor"),
        "webpage_url": info.get("webpage_url") or info.get("original_url"),
        "source_duration": info.get("duration"),
        "section_start": info.get("section_start"),
        "section_end": info.get("section_end"),
        "upload_date": info.get("upload_date"),
        "uploader": info.get("uploader") or info.get("channel"),
        "license": info.get("license"),
        "format_id": info.get("format_id"),
        "path": str(media_path.relative_to(output_dir)),
        "info_json": str(info_path.relative_to(output_dir)) if info_path.exists() else None,
        "fingerprint": source_fingerprint(media_path),
    }


def _manifest_key(entry: dict) -> str:
    """Identify one acquired asset without collapsing distinct time sections."""
    return json.dumps(
        [
            entry.get("webpage_url") or entry.get("id"),
            entry.get("section_start"),
            entry.get("section_end"),
            entry.get("format_id"),
            entry.get("path"),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def update_manifest(output_dir: Path, media_paths: list[Path]) -> Path:
    manifest_path = output_dir / "ingest-manifest.json"
    previous = _read_json(manifest_path)
    old_entries = previous.get("items") if isinstance(previous.get("items"), list) else []
    by_key: dict[str, dict] = {}
    for entry in old_entries:
        if not isinstance(entry, dict):
            continue
        by_key[_manifest_key(entry)] = entry
    for media_path in media_paths:
        entry = _manifest_entry(media_path, output_dir)
        by_key[_manifest_key(entry)] = entry
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "items": sorted(by_key.values(), key=lambda item: str(item.get("path", ""))),
    }
    atomic_write_json(manifest_path, payload)
    return manifest_path


def ingest(args: argparse.Namespace) -> tuple[list[Path], Path]:
    validate_options(args)
    for url in args.urls:
        validate_url(url, allow_private_network=args.allow_private_network)
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise IngestError("yt-dlp is required; install it with `uv tool install yt-dlp`")

    output_dir = resolve_output_dir(args.output_dir)
    command = build_command(yt_dlp, args.urls, output_dir, args)
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise IngestError(f"yt-dlp failed with exit code {completed.returncode}")

    media_paths: list[Path] = []
    for line in completed.stdout.splitlines():
        candidate = Path(line.strip()).expanduser()
        if not line.strip() or not candidate.is_file():
            continue
        candidate = candidate.resolve()
        try:
            candidate.relative_to(output_dir)
        except ValueError as exc:
            raise IngestError("yt-dlp reported an output outside the requested directory") from exc
        if candidate.name.endswith(".info.json"):
            continue
        media_paths.append(candidate)
    manifest = update_manifest(output_dir, media_paths)
    inventory_edit_dir = getattr(args, "edit_dir", None)
    if inventory_edit_dir is None and output_dir.name == "downloads" and output_dir.parent.name == "edit":
        inventory_edit_dir = output_dir.parent
    if inventory_edit_dir is not None and media_paths:
        edit_dir = Path(inventory_edit_dir).expanduser().resolve()
        source_ids = assign_source_ids(media_paths, edit_dir)
        write_sources_manifest(
            edit_dir,
            source_ids,
            metadata={
                path: {
                    "provenance_manifest": portable_path(manifest, edit_dir),
                    "provenance": _manifest_entry(path, output_dir),
                }
                for path in media_paths
            },
        )
    return media_paths, manifest


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Safely download online video/audio with yt-dlp")
    ap.add_argument("urls", nargs="+", help="One or more public http(s) media URLs")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("edit/downloads"),
        help="Destination directory (default: ./edit/downloads)",
    )
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Also merge downloads into this project's sources.json (inferred for an edit/downloads destination)",
    )
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--max-filesize", default="2G")
    ap.add_argument("--audio-only", action="store_true", help="Extract M4A audio only")
    ap.add_argument("--playlist", action="store_true", help="Allow a bounded playlist download")
    ap.add_argument("--playlist-limit", type=int, default=20)
    ap.add_argument("--start", type=float, help="Optional section start in seconds")
    ap.add_argument("--end", type=float, help="Optional section end in seconds")
    ap.add_argument(
        "--allow-private-network",
        action="store_true",
        help="Allow localhost/private-network sources (unsafe for untrusted URLs)",
    )
    return ap


def main() -> None:
    args = parser().parse_args()
    try:
        paths, manifest = ingest(args)
    except IngestError as exc:
        print(f"ingest: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if paths:
        for path in paths:
            print(path)
    else:
        print("no new downloads (already archived or filtered)")
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
