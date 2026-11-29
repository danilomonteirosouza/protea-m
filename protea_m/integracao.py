"""Integração ponta a ponta: registro (MARSOCH ou formulário de coleta) → SaidaPreditiva → História Social.

Fontes da SaidaPreditiva (``--preditivo``):
- ``operacao``: modelo de operação congelado do módulo preditivo
  (``protea_m.preditivo.operacao.prever``; ``resultados_tese/preditivo/modelo_operacao/``);
- ``arquivo:<csv>``: predições já calculadas (``predicoes_teste.csv`` ou ``predicoes_protea.csv``);
- ``simulado``: adaptador que respeita o contrato sem modelo (testes e demonstração).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .contratos import ABSTER, EXPLICAR, N_NIVEIS, SaidaPreditiva

COLUNAS_SAIDA = (["codigo_crianca", "nivel_previsto"] + [f"p{k}" for k in range(1, 8)]
                 + ["f_binaria", "pred_binaria", "decisao_cefc", "explicador", "top3", "versao_modelo"])


def ler_registros(caminho: str | Path) -> list[dict]:
    """Lê CSV da MARSOCH ou do formulário de coleta; ``id`` = coluna id ou codigo_crianca."""
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        regs = list(csv.DictReader(f))
    out = []
    for r in regs:
        r = {k: v for k, v in r.items() if k is not None}
        if not r.get("id"):
            r["id"] = r.get("codigo_crianca") or ""
        for k, v in list(r.items()):
            if isinstance(v, str) and v.strip().lstrip("-").replace(".", "", 1).isdigit():
                r[k] = float(v) if "." in v else int(v)
        out.append(r)
    return out


class PreditorSimulado:
    """Adaptador sem modelo: nível pela coluna ``nivel_matriz`` (se houver) e decisão determinística."""

    versao = "simulado-1.0"

    def __init__(self, decisao: str | None = None):
        self.decisao = decisao

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        saidas = []
        for r in registros:
            y = int(r.get("nivel_matriz") or r.get("nivel_atribuido") or 1)
            p = [0.02] * N_NIVEIS
            p[y - 1] = 1 - 0.02 * (N_NIVEIS - 1)
            f = sum(p[4:])
            h = int(hashlib.sha256(str(r["id"]).encode()).hexdigest(), 16)
            dec = self.decisao or (EXPLICAR if h % 2 else ABSTER)
            saidas.append(SaidaPreditiva(str(r["id"]), y, p, f, int(f >= 0.5), dec, "simulado", [], self.versao))
        return saidas


class PreditorOperacao:
    """Modelo de operação congelado publicado pelo agente PREDITIVO (mesma interface no provisório e no definitivo)."""

    def __init__(self, diretorio: str | Path | None = None, explicador: str | None = None):
        self.diretorio, self.explicador = diretorio, explicador

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        from .preditivo.operacao import prever
        return prever(list(registros), self.diretorio, self.explicador)


class PreditorArquivo:
    """Predições de um CSV (colunas do contrato; ``decisao_<explicador>`` também é aceita)."""

    def __init__(self, caminho: str | Path, explicador: str | None = None, modelo: str = "elm"):
        self.caminho, self.explicador, self.modelo = Path(caminho), explicador, modelo
        with self.caminho.open(encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
        if linhas and "modelo" in linhas[0]:
            linhas = [l for l in linhas if l["modelo"] == modelo]
        self.linhas = {(l.get("id") or l.get("codigo_crianca")): l for l in linhas}

    def _decisao(self, l: dict) -> str | None:
        if l.get("decisao_cefc"):
            return l["decisao_cefc"]
        if self.explicador and l.get(f"decisao_{self.explicador}"):
            return l[f"decisao_{self.explicador}"]
        return None

    def saida(self, ident: str) -> SaidaPreditiva | None:
        l = self.linhas.get(ident)
        if l is None or self._decisao(l) not in (EXPLICAR, ABSTER):
            return None
        p = [float(l[f"p{k}"]) for k in range(1, 8)]
        soma = sum(p)
        p = [v / soma for v in p]
        f = sum(p[4:])
        top3 = json.loads(l["top3"]) if l.get("top3") else []
        return SaidaPreditiva(ident, int(l["nivel_previsto"]), p, f, int(f >= 0.5), self._decisao(l),
                              l.get("explicador") or self.explicador or "", top3,
                              l.get("versao_modelo") or f"arquivo:{self.caminho.name}")

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        out = []
        for r in registros:
            s = self.saida(str(r["id"]))
            if s is None:
                raise KeyError(f"sem predição com decisão para {r['id']} em {self.caminho}")
            out.append(s)
        return out


def criar_preditor(spec: str, explicador: str | None = None):
    if spec == "simulado":
        return PreditorSimulado()
    if spec == "operacao":
        return PreditorOperacao(explicador=explicador)
    if spec.startswith("operacao:"):
        return PreditorOperacao(spec.split(":", 1)[1], explicador)
    if spec.startswith("arquivo:"):
        return PreditorArquivo(spec.split(":", 1)[1], explicador)
    raise ValueError(f"--preditivo inválido: {spec} (use operacao, operacao:<dir>, arquivo:<csv> ou simulado)")


def salvar_predicoes(saidas: list[SaidaPreditiva], caminho: str | Path) -> Path:
    """CSV de predições para a validação clínica (``predicoes_protea.csv``)."""
    p = Path(caminho)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_SAIDA)
        w.writeheader()
        for s in saidas:
            w.writerow({"codigo_crianca": s.id, "nivel_previsto": s.nivel_previsto,
                        **{f"p{k + 1}": s.p_calibrada[k] for k in range(7)}, "f_binaria": s.f_binaria,
                        "pred_binaria": s.pred_binaria, "decisao_cefc": s.decisao_cefc, "explicador": s.explicador,
                        "top3": json.dumps(s.top3, ensure_ascii=False), "versao_modelo": s.versao_modelo})
    return p


def gerar_historias(registros: list[dict], preditor, destino: str | Path, gerador=None,
                    gerar_imagem: bool = True) -> list[dict]:
    """Fluxo completo por criança; cada história vai para ``destino/<id>/`` (JSON, PNG e κ)."""
    from .generativo.pipeline import Gerador
    g = gerador or Gerador()
    saidas = preditor.prever(registros)
    resumos = []
    for reg, s in zip(registros, saidas):
        res = g.roteirizar(s, reg)
        resumos.append((res, reg))
    if gerar_imagem:
        g.liberar_texto()
    out = []
    for res, _reg in resumos:
        pasta = Path(destino) / str(res.id)
        if gerar_imagem:
            g.ilustrar(res, pasta)
        else:
            from .generativo.especificacao import Especificacao
            from .generativo.pipeline import salvar
            res.arquivos = salvar(res, None, pasta, res.instrucao, Especificacao.de_dict(res.especificacao))
        out.append(res.resumo() | {"pasta": str(pasta)})
    return out
