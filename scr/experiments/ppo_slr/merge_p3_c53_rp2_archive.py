"""Reassemble C53-RP2 gzip shards and verify raw SHA-256 values."""
from __future__ import annotations
import argparse, gzip, hashlib, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("archive_dir", type=Path); ap.add_argument("--output-dir", type=Path, default=None); args = ap.parse_args()
    archive = args.archive_dir; out = args.output_dir or archive.parent
    meta = json.loads((archive / "archive_parts_manifest.json").read_text(encoding="utf8"))
    checked = {}
    for item in meta.values():
        compressed = b"".join((archive / part["path"]).read_bytes() for part in item["parts"])
        if hashlib.sha256(compressed).hexdigest() != item["compressed_sha256"]:
            raise SystemExit(f"compressed hash mismatch: {item['source']}")
        raw = gzip.decompress(compressed)
        if hashlib.sha256(raw).hexdigest() != item["raw_sha256"] or len(raw) != item["raw_bytes"]:
            raise SystemExit(f"raw hash mismatch: {item['source']}")
        target = out / item["source"]; target.write_bytes(raw)
        checked[item["source"]] = {"bytes": len(raw), "sha256": item["raw_sha256"], "parts": len(item["parts"])}
    print(json.dumps({"verified": True, "files": checked}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
