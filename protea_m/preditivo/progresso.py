"""Log de progresso com ETA (arquivo + saída padrão)."""
from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path


def criar_logger(arquivo: Path, nome: str = "protea_m.preditivo") -> logging.Logger:
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(nome)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(arquivo, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    # Atributo exigido por dependable_xai.logging_utils.log
    lg.cefc_progress = {}
    return lg


def fmt_dur(s: float) -> str:
    s = max(0, int(s))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


class Progresso:
    """Contador de tarefas com ETA ponderado pelo custo estimado de cada tarefa."""

    def __init__(self, logger: logging.Logger, etapa: str, pesos: dict[str, float]):
        self.lg = logger
        self.etapa = etapa
        self.pesos = dict(pesos)
        self.total = sum(self.pesos.values()) or 1.0
        self.feito = 0.0
        self.inicio = time.time()
        self.feito_nesta_sessao = 0.0

    def ja_feito(self, chave: str) -> None:
        self.feito += self.pesos.get(chave, 0.0)

    def concluir(self, chave: str, extra: str = "") -> None:
        w = self.pesos.get(chave, 0.0)
        self.feito += w
        self.feito_nesta_sessao += w
        dec = time.time() - self.inicio
        taxa = self.feito_nesta_sessao / dec if dec > 0 else 0.0
        resto = (self.total - self.feito) / taxa if taxa > 0 else float("nan")
        pct = 100.0 * self.feito / self.total
        eta = fmt_dur(resto) if math.isfinite(resto) else "?"
        self.lg.info(f"[{self.etapa}] concluído {chave} | {pct:5.1f}% | decorrido {fmt_dur(dec)} "
                     f"| ETA {eta} {extra}")
