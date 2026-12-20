"""Install the pinned local ONNX models from RapidOCR's public model registry."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from line_ocr import _MODEL_FILES


_BASE = 'https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/'


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def install():
    root=Path(os.environ.get('CURSEWASH_RAPIDOCR_MODEL_DIR') or
              Path(__file__).resolve().parent/'ocr-tools'/'rapidocr')
    root.mkdir(parents=True,exist_ok=True)
    for kind,(name,expected) in _MODEL_FILES.items():
        target=root/name
        if target.is_file() and _digest(target)==expected:
            print(f'{name}: already verified')
            continue
        suffix='PP-OCRv6/det/' if kind=='detector' else 'PP-OCRv5/rec/'
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=root,suffix='.part',delete=False) as handle:
                temporary=Path(handle.name)
                with urlopen(_BASE+suffix+name,timeout=90) as response:
                    while chunk:=response.read(1024*1024):handle.write(chunk)
            if _digest(temporary)!=expected:
                raise RuntimeError(f'SHA-256 check failed for {name}')
            os.replace(temporary,target)
            print(f'{name}: installed and verified')
        finally:
            if temporary is not None:temporary.unlink(missing_ok=True)


if __name__=='__main__':
    install()
