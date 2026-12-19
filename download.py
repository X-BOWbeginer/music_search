"""Download pinned inputs and verify each file before use."""

import hashlib
from pathlib import Path
from urllib.request import urlopen
import shutil

REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"
MODEL = f"https://huggingface.co/m-a-p/MERT-v1-330M/resolve/{REVISION}/"
LISTS = "https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/"
ARCHIVE = "http://labrosa.ee.columbia.edu/projects/coversongs/covers80/"
FILES = {
    "covers80.tgz": "95963c5b8f3c2d81c3f6d6535de72b95d9efe355802a821933b4f7fe02d0b8c4",
    "list1.txt": "a174e71b9a60993e89b53b58bb8399b9e1f6baf996465de7b7481285e62bc962",
    "list2.txt": "5152a468b8d46af98f5f0a1ad2f0e5df962716a3da491c75a2dc295a1acc3b7c",
    "model/config.json": "a5b40f9db03c84f29e3114abe813a9226178d5437b517d45cd4c2924ac3d0ce0",
    "model/configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
    "model/modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
    "model/preprocessor_config.json": "c623b903eb1967474b27522975cfb81638e265df99aa640d2c0bd87a987ab538",
    "model/pytorch_model.bin": "0c03774d821a6ad972cb48220b128a10ebea2c790116bd0fd35e5a013f8017f6",
}


def download():
    for name, expected in FILES.items():
        dest = Path("data") / name
        source = dest
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            base = MODEL if name.startswith("model/") else LISTS
            if name == "covers80.tgz":
                base = ARCHIVE
            source = dest.with_suffix(dest.suffix + ".part")
            with urlopen(base + dest.name, timeout=120) as response, source.open("wb") as file:
                shutil.copyfileobj(response, file)
        with source.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
        if source != dest:
            source.replace(dest)
        print("Verified", name)


if __name__ == "__main__":
    download()
