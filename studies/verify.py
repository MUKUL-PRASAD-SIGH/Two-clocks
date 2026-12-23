"""Index downloaded studies without executing their contents."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parent
files, medians = [], []
for path in sorted(root.glob("0[1-9]/*"), key=lambda p: p.as_posix().casefold()):
    name = path.relative_to(root).as_posix()
    data = path.read_bytes()
    rows = []
    if path.suffix == ".ipynb":
        book = json.loads(data)
        if book["nbformat"] != 4 or not book["cells"]:
            raise ValueError(name)
        kind = "notebook"
    elif path.suffix == ".zip":
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(name)
            tables = [n for n in archive.namelist() if n.endswith("/medians.csv")]
            if tables:
                table, = tables
                rows = list(csv.DictReader(archive.read(table).decode().splitlines()))
                for row in rows:
                    medians.append(dict(bundle=name, **row))
                kind = "GPU"
            else:
                kind = "CPU" if "_cpu_" in name else "lab"
    else:
        raise ValueError(name)
    files.append(dict(path=name, kind=kind, bytes=len(data), rows=len(rows),
                      sha256=hashlib.sha256(data).hexdigest()))

for filename, records in [("inventory.csv", files), ("medians.csv", medians)]:
    fields = list(dict.fromkeys(key for row in records for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    target = root / filename
    if target.exists():
        if target.read_text(encoding="utf8") != buffer.getvalue():
            raise ValueError(f"{filename} differs from archive contents")
    else:
        target.write_bytes(buffer.getvalue().encode())
print(f"{len(files)} files, {len(medians)} medians, "
      f"{sum(row['exact'] == 'True' for row in medians)} marked exact")
