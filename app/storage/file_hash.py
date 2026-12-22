"""Content fingerprints of uploaded files (used to spot the same PDF uploaded twice)."""
import hashlib

_BLOCK = 1 << 20   # read big PDFs a megabyte at a time


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_BLOCK), b""):
            h.update(block)
    return h.hexdigest()
