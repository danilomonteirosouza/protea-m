"""Formatação dos resultados para a tese: valores.json, tabelas booktabs e marcação de dados fictícios."""
from __future__ import annotations

import json
import math
from pathlib import Path

MARCA_FICTICIO = "FICTICIO.txt"


def fmt(x, casas: int = 2, pct: bool = False) -> str:
    """Número com vírgula decimal (pt-BR); '---' para ausente."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    v = 100 * x if pct else x
    s = f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def fmt_ic(est, li, ls, casas=2, pct=False) -> str:
    return f"{fmt(est, casas, pct)} [{fmt(li, casas, pct)}; {fmt(ls, casas, pct)}]"


def fmt_miq(m, q1, q3, casas=1) -> str:
    return f"{fmt(m, casas)} [{fmt(q1, casas)}--{fmt(q3, casas)}]"


class Saida:
    """Acumula valores e tabelas e grava em ``destino``; recusa gravar dados fictícios em resultados_tese."""

    def __init__(self, destino: str | Path, ficticio: bool):
        self.destino = Path(destino)
        self.ficticio = ficticio
        if ficticio and "resultados_tese" in self.destino.resolve().parts:
            raise RuntimeError("dados FICTÍCIOS não podem ser gravados em resultados_tese/")
        self.valores: dict = {}
        self.tabelas: dict[str, str] = {}
        self.figuras: list[Path] = []

    def valor(self, chave: str, v, casas: int = 2, pct: bool = False, texto: str | None = None):
        num = None if v is None or (isinstance(v, float) and math.isnan(v)) else (
            round(100 * v, casas) if pct else (round(v, casas) if isinstance(v, float) else v))
        self.valores[chave] = {"valor": num, "texto": texto if texto is not None else fmt(v, casas, pct)}

    def tabela(self, nome: str, linhas: list[list[str]]):
        def lin(l):
            if len(l) == 1 and str(l[0]).lstrip().startswith(("\\midrule", "\\cmidrule", "\\hline")):
                return str(l[0])  # regra horizontal: sem "\\" ao final
            return " & ".join(map(str, l)) + r" \\"
        self.tabelas[nome] = "\n".join(lin(l) for l in linhas) + "\n"

    def caminho_figura(self, nome: str) -> Path:
        d = self.destino / "figuras"
        d.mkdir(parents=True, exist_ok=True)
        p = d / nome
        self.figuras.append(p)
        return p

    def gravar(self, extra: dict | None = None) -> Path:
        self.destino.mkdir(parents=True, exist_ok=True)
        (self.destino / "tabelas").mkdir(exist_ok=True)
        for nome, corpo in self.tabelas.items():
            (self.destino / "tabelas" / f"{nome}.tex").write_text(corpo, encoding="utf-8")
        dados = {"ficticio": self.ficticio, "valores": self.valores, **(extra or {})}
        p = self.destino / "valores.json"
        p.write_text(json.dumps(dados, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if self.ficticio:
            (self.destino / MARCA_FICTICIO).write_text("DADOS FICTÍCIOS DE TESTE — NUNCA USAR NA TESE\n",
                                                       encoding="utf-8")
        return p


def fmt_p(p) -> str:
    """p-valor com 3 casas; abaixo de 0,001 como '$<$ 0,001'."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "---"
    return "$<$ 0,001" if p < 0.001 else fmt(p, 3)
