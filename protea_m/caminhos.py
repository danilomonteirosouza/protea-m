"""Caminhos gravados em manifestos e registros: relativos à raiz do repositório, sem dados da máquina local."""
from __future__ import annotations

import os
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parents[1]


def publico(caminho: str | Path | None) -> str | None:
    """Caminho relativo à raiz do repositório (com ``/``); fora dela, ``../...``; em outro disco, só o nome."""
    if caminho is None or str(caminho) == "":
        return None if caminho is None else ""
    p = Path(caminho)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return Path(os.path.relpath(p.resolve(), RAIZ_REPO)).as_posix()
    except ValueError:  # Windows: outro disco
        return p.name


def comando_publico(argv: list[str]) -> str:
    """Linha de comando legível e portátil: ``python -m <módulo> ...`` em vez do caminho do ``__main__.py``."""
    if not argv:
        return ""
    primeiro = Path(argv[0])
    if primeiro.name == "__main__.py":
        try:
            modulo = ".".join(primeiro.resolve().parent.relative_to(RAIZ_REPO).parts)
        except ValueError:
            modulo = primeiro.parent.name
        cabeca = f"python -m {modulo}"
    else:
        cabeca = publico(argv[0]) or argv[0]
    return " ".join([cabeca, *argv[1:]])
