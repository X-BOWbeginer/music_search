"""Extract trusted Discogs-VINet archives with Windows-safe module names."""
from pathlib import Path
import zipfile

for name in ("main", "old"):
    with zipfile.ZipFile(f"data/{name}.zip") as archive:
        for file in archive.namelist():
            if file.endswith("/"):
                continue
            path = Path("data", name, file.replace("aux.py", "auxiliary.py"))
            path.parent.mkdir(exist_ok=True, parents=True)
            data = archive.read(file)
            if file.endswith(".py"):
                data = data.replace(b".aux ", b".auxiliary ")
            path.write_bytes(data)

