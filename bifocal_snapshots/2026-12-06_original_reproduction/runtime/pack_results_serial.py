"""Archive all reproduction inputs, plans, results and logs as Git-sized volumes."""
import gzip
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
with lzma.open(archive, "wb", preset=1) as compressed:
    with tarfile.open(fileobj=compressed, mode="w|") as tar:
        for path in paths:
            relative = path.relative_to(base)
            data = gzip.decompress(path.read_bytes()) if path.name.endswith(".json.gz") else path.read_bytes()
            name = str(relative)[:-3] if path.name.endswith(".json.gz") else str(relative)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
            entries.append({"source": str(relative), "archive": name, "bytes": len(data)})
expected = {entry["archive"]: entry for entry in entries}
verified = 0
with tarfile.open(archive, "r|xz") as tar:
    for item in tar:
        source = base / expected[item.name]["source"]
        data = gzip.decompress(source.read_bytes()) if source.name.endswith(".json.gz") else source.read_bytes()
        assert tar.extractfile(item).read() == data, item.name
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
            "plan_count": sum(entry["source"].startswith(("grid/plans/", "arrival/plans/")) for entry in entries),
            "archive_bytes": archive.stat().st_size, "parts": parts,
            "layout": "JSON plan payloads preserved byte for byte; per-file gzip removed, names end in .json. All other file bytes and paths unchanged.",
            "entries": entries}
assert manifest["plan_count"] == 11037
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
archive.unlink()
print(json.dumps({k:v for k,v in manifest.items() if k != "entries"}), flush=True)
