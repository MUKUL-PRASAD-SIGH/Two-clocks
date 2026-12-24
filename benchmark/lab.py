"""Materialize the measured V17 lab only in a fresh directory."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

LAB = Path("labs/v17/TwoClock_V17_Lab.zip")
RECEIPT = Path("results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip")
LAB_HASH = "7b4a56982acc54156745bf22cc28f19d02fe161cf7c9f3307be487783f929c4f"


def unpack(destination):
    if sha256(LAB.read_bytes()).hexdigest() != LAB_HASH:
        raise ValueError("V17 lab checksum mismatch")
    with ZipFile(LAB) as lab:
        if lab.read("submission.py") != Path("submission.py").read_bytes():
            raise ValueError("Root adapter differs from the measured V17 lab")
        destination.mkdir()
        lab.extractall(destination)
