"""Carga da MARSOCH v2.2.1 e montagem do vetor de 83 entradas (Eq. do vetor de características).

A ordem das colunas segue os blocos da Tabela de grupos de variáveis da tese:
demografia (2), habilidades dialógicas (5), funções comunicativas (7), meios de
comunicação (5), comportamentos da Matriz (38), compreensão e cognição (6),
sínteses do PROC (3), contexto (8) e perfil sensorial (9).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BLOCOS: list[tuple[str, list[str]]] = [
    ("dem", ["idade_meses", "sexo_f"]),
    ("dia", ["intencao_comunicativa", "inicia_interacao", "responde_interlocutor",
             "aguarda_turno", "participa_atividade"]),
    ("fun", ["funcao_instrumental", "funcao_protesto", "funcao_interativa", "funcao_nomeacao",
             "funcao_informativa", "funcao_heuristica", "funcao_narrativa"]),
    ("mei", ["usa_oralidade", "gestos", "vocalizacoes", "meio_com_oralidade",
             "contextualizacao_linguagem"]),
    ("com", [f"comp_{i:02d}" for i in range(1, 39)]),
    ("cog", ["compreensao_verbal", "manipulacao_objetos", "simbolismo",
             "organizacao_brinquedo", "imitacao_gestual", "imitacao_sonora"]),
    ("sin", ["habilidades_expressivas", "compreensao_linguagem_verbal",
             "desenvolvimento_cognitivo"]),
    ("ctx", ["ambiente_casa", "ambiente_clinica", "ambiente_escola", "parceiro_familia",
             "parceiro_professor", "parceiro_amigo", "parceiro_terapeuta", "suporte_necessario"]),
    ("sen", ["sens_registro_baixo", "sens_busca_sensorial", "sens_sensibilidade", "sens_evitacao",
             "reat_auditiva", "reat_visual", "reat_tatil", "reat_vestibular", "reat_oral"]),
]
TAMANHOS_BLOCOS = {"dem": 2, "dia": 5, "fun": 7, "mei": 5, "com": 38, "cog": 6, "sin": 3,
                   "ctx": 8, "sen": 9}
VARIAVEIS_ENTRADA: list[str] = [c for _, cols in BLOCOS for c in cols]
COLUNAS_PROC = ["proc_expressiva", "proc_compreensao", "proc_cognitivo", "proc_total"]
ALVOS = ["nivel_matriz", "alvo_binario", "canal_comunicacao"]
ORGANIZACAO = ["id", "fold", "subconjunto_binario"]
N_NIVEIS = 7

# Tabela de cruzamento PROC x Matriz (tab:cruzamento_proc_matriz), limites superiores inclusivos.
FAIXAS_PROC = [(0, 20, 1), (21, 40, 2), (41, 60, 3), (61, 80, 4), (81, 100, 5), (101, 120, 6),
               (121, 200, 7)]

# Base MARSOCH: variável de ambiente PROTEA_MARSOCH_CSV ou o clone vizinho dados/marsoch.
CAMINHO_PADRAO = Path(os.environ.get("PROTEA_MARSOCH_CSV") or
                      Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv")


def nivel_regra_proc(proc_total: np.ndarray) -> np.ndarray:
    """Converte a pontuação total do PROC no nível da Matriz pela Tabela de cruzamento."""
    p = np.asarray(proc_total, dtype=float)
    out = np.full(p.shape, -1, dtype=int)
    for lo, hi, nivel in FAIXAS_PROC:
        out[(p >= lo) & (p <= hi)] = nivel
    if (out < 0).any():
        raise ValueError("pontuação PROC fora de 0..200")
    return out


@dataclass(frozen=True)
class BaseMarsoch:
    ids: np.ndarray            # str
    X: np.ndarray              # (N, 83) float, ordem dos blocos
    y: np.ndarray              # (N,) int 1..7
    dobra: np.ndarray          # (N,) int 1..5
    proc_total: np.ndarray     # (N,) int (usado só pela regra PROC)
    variaveis: list[str]
    sha256: str
    caminho: str

    @property
    def b(self) -> np.ndarray:
        return (self.y >= 5).astype(int)


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def carregar_marsoch(caminho: str | Path | None = None) -> BaseMarsoch:
    caminho = Path(caminho) if caminho else CAMINHO_PADRAO
    df = pd.read_csv(caminho)
    faltando = [c for c in VARIAVEIS_ENTRADA + COLUNAS_PROC + ALVOS + ORGANIZACAO if c not in df]
    if faltando:
        raise ValueError(f"colunas ausentes na MARSOCH: {faltando}")
    assert len(VARIAVEIS_ENTRADA) == 83 == len(set(VARIAVEIS_ENTRADA))
    assert [len(c) for _, c in BLOCOS] == list(TAMANHOS_BLOCOS.values())
    vetor = df[VARIAVEIS_ENTRADA]
    if vetor.isna().any().any():
        raise ValueError("a MARSOCH não deve conter células vazias")
    return BaseMarsoch(
        ids=df["id"].astype(str).to_numpy(),
        X=vetor.to_numpy(dtype=float),
        y=df["nivel_matriz"].to_numpy(dtype=int),
        dobra=df["fold"].to_numpy(dtype=int),
        proc_total=df["proc_total"].to_numpy(dtype=int),
        variaveis=list(VARIAVEIS_ENTRADA),
        sha256=sha256_arquivo(caminho),
        caminho=str(caminho),
    )


def matriz_de_registros(registros: list[dict]) -> np.ndarray:
    """Monta o vetor de 83 entradas a partir de registros (dicts com os nomes do codebook)."""
    linhas = []
    for r in registros:
        faltando = [c for c in VARIAVEIS_ENTRADA if c not in r]
        if faltando:
            raise ValueError(f"registro {r.get('id', '?')} sem as variáveis {faltando}")
        linhas.append([float(r[c]) for c in VARIAVEIS_ENTRADA])
    return np.asarray(linhas, dtype=float).reshape(-1, len(VARIAVEIS_ENTRADA))
