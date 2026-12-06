"""Archive all reproduction inputs, plans, results and logs as Git-sized volumes."""
import gzip
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import io
import json
import lzma
from pathlib import Path
import tarfile

base = Path(__file__).resolve().parent
validation = json.loads((base / "receipts/validation.json").read_text())
assert validation["complete"] and validation["verified_plans"] == 11037
out = base / "backup_bundle"
out.mkdir(exist_ok=True)
(base / "environment_packages.json").write_text(json.dumps(
    {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
    sort_keys=True, indent=2) + "\n")
paths = sorted(p for p in base.rglob("*") if p.is_file()
               and not p.relative_to(base).match("logs/pack_*.out")
               and not any(part in {"backup_bundle", "__pycache__", ".mpl-cache"} for part in p.relative_to(base).parts))
archive = out / "complete.tar.xz"
entries = []

def read_payload(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.name.endswith(".json.gz") else data

def verify_payload(item):
    source, archived = item
    assert read_payload(source) == archived, str(source)

with ThreadPoolExecutor(max_workers=16) as pool, lzma.open(archive, "wb", preset=1) as compressed:
    with tarfile.open(fileobj=compressed, mode="w|") as tar:
        for start in range(0, len(paths), 32):
            batch = paths[start:start + 32]
            for path, data in zip(batch, pool.map(read_payload, batch)):
                relative = path.relative_to(base)
                name = str(relative)[:-3] if path.name.endswith(".json.gz") else str(relative)
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
                entries.append({"source": str(relative), "archive": name, "bytes": len(data)})
            if len(entries) % 512 == 0:
                print(json.dumps({"archived_files": len(entries), "total_files": len(paths)}), flush=True)
expected = {entry["archive"]: entry for entry in entries}
verified = 0
with ThreadPoolExecutor(max_workers=16) as pool, tarfile.open(archive, "r|xz") as tar:
    batch = []
    for item in tar:
        source = base / expected[item.name]["source"]
        batch.append((source, tar.extractfile(item).read()))
        if len(batch) == 32:
            for _ in pool.map(verify_payload, batch):
                verified += 1
            batch = []
            if verified % 512 == 0:
                print(json.dumps({"byte_verified_files": verified, "total_files": len(paths)}), flush=True)
    for _ in pool.map(verify_payload, batch):
        verified += 1
assert verified == len(entries)
parts = []
with archive.open("rb") as source:
    index = 0
    while block := source.read(45 * 1024 * 1024):
        destination = out / f"complete.tar.xz.part{index:03d}"
        destination.write_bytes(block)
        parts.append({"file": destination.name, "bytes": len(block)})
        index += 1
manifest = {"complete": True, "files": len(entries), "byte_verified_files": verified,
            "io_workers": 16, "read_batch": 32,
            "plan_count": sum(entry["source"].startswith(("grid/plans/", "arrival/plans/")) for entry in entries),
            "archive_bytes": archive.stat().st_size, "parts": parts,
            "layout": "JSON plan payloads preserved byte for byte; per-file gzip removed, names end in .json. All other file bytes and paths unchanged.",
            "entries": entries}
assert manifest["plan_count"] == 11037
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
archive.unlink()
print(json.dumps({k:v for k,v in manifest.items() if k != "entries"}), flush=True)
