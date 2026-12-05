"""Local model management. Models are downloaded once, on explicit request,
and then used fully offline."""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..errors import ProviderError

_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    url: str
    dirname: str  # top-level directory inside the archive
    size_mb: int


MODELS: dict[str, ModelSpec] = {
    "zipformer-en": ModelSpec(
        "zipformer-en",
        "English streaming zipformer (best English accuracy of the small models)",
        f"{_RELEASE}/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        "sherpa-onnx-streaming-zipformer-en-2023-06-26",
        310,
    ),
    "zipformer-en-20m": ModelSpec(
        "zipformer-en-20m",
        "English streaming zipformer, 20M params (smaller and faster, less accurate)",
        f"{_RELEASE}/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
        "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
        128,
    ),
}

DEFAULT_MODEL = "zipformer-en"


def models_dir() -> Path:
    env = os.environ.get("OPEN_DICT_MODELS")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "open-dict" / "models"


def resolve_model(name_or_path: str | None) -> Path | None:
    """Return the model directory for a known name or an explicit path, if present."""
    name_or_path = name_or_path or DEFAULT_MODEL
    if name_or_path in MODELS:
        p = models_dir() / MODELS[name_or_path].dirname
    else:
        p = Path(name_or_path).expanduser()
    return p if p.is_dir() else None


def _safe_extract(archive: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for member in archive.getmembers():
        target = (dest / member.name).resolve()
        if root != target and root not in target.parents:
            raise ProviderError(f"Unsafe path in model archive: {member.name}")
        if member.issym() or member.islnk() or member.isdev():
            raise ProviderError(f"Unsupported entry in model archive: {member.name}")
    archive.extractall(dest)  # members validated above


def download_model(name: str, progress: Callable[[int, int], None] | None = None) -> Path:
    try:
        spec = MODELS[name]
    except KeyError:
        raise ProviderError(f"Unknown model '{name}'. Known: {', '.join(MODELS)}") from None

    dest_root = models_dir()
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root / spec.dirname
    if final.is_dir():
        return final

    with tempfile.TemporaryDirectory(dir=dest_root) as tmp:
        archive_path = Path(tmp) / "model.tar.bz2"
        try:
            with urllib.request.urlopen(spec.url) as resp, open(archive_path, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                done = 0
                while block := resp.read(1 << 20):
                    out.write(block)
                    done += len(block)
                    if progress:
                        progress(done, total)
        except OSError as e:
            raise ProviderError(f"Failed to download model '{name}': {e}") from e

        extract_dir = Path(tmp) / "x"
        with tarfile.open(archive_path, "r:bz2") as tf:
            _safe_extract(tf, extract_dir)
        shutil.move(str(extract_dir / spec.dirname), str(final))
    return final
