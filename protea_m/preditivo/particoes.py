"""Particionamento da validação cruzada aninhada (Seção de protocolo experimental).

- Dobras externas: coluna de dobra da MARSOCH (K_out = 5), teste = 700 registros.
- Dobras internas: K_in = 3, estratificadas por nível, só em D_tr.
- Holdout de calibração: D_tr = D_fit (80%) U D_cal (20%); D_cal = D_temp (20%) U D_cefc (80%),
  todos estratificados por nível => 2.240 / 112 / 448 por dobra.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from .elm import semente_estavel

FRACAO_CAL = 0.20     # D_cal / D_tr
FRACAO_TEMP = 0.20    # D_temp / D_cal


@dataclass(frozen=True)
class ParticaoExterna:
    dobra: int                 # 1..5 (0 = modelo de operação, base inteira)
    te: np.ndarray             # índices na base
    tr: np.ndarray
    fit: np.ndarray
    temp: np.ndarray
    cefc: np.ndarray
    internas: list[tuple[np.ndarray, np.ndarray]]  # (treino, validação) em índices da base

    def verificar(self, n_total: int) -> None:
        conj = [set(self.te.tolist()), set(self.fit.tolist()), set(self.temp.tolist()),
                set(self.cefc.tolist())]
        for i in range(len(conj)):
            for j in range(i + 1, len(conj)):
                if conj[i] & conj[j]:
                    raise AssertionError("subconjuntos não disjuntos")
        if set(self.tr.tolist()) != conj[1] | conj[2] | conj[3]:
            raise AssertionError("D_tr != D_fit U D_temp U D_cefc")
        if set(self.te.tolist()) & set(self.tr.tolist()):
            raise AssertionError("teste e treino externo se sobrepõem")
        if self.dobra > 0 and len(self.te) + len(self.tr) != n_total:
            raise AssertionError("união das partições externas incompleta")
        for a, b in self.internas:
            if set(a.tolist()) & set(b.tolist()):
                raise AssertionError("dobras internas sobrepostas")
            if not set(a.tolist()) | set(b.tolist()) == set(self.tr.tolist()):
                raise AssertionError("dobras internas não cobrem D_tr")


def _holdout(tr: np.ndarray, y: np.ndarray, semente: int):
    fit, cal = train_test_split(tr, test_size=FRACAO_CAL, stratify=y[tr],
                                random_state=semente % (2**32))
    temp, cefc = train_test_split(cal, test_size=1.0 - FRACAO_TEMP, stratify=y[cal],
                                  random_state=(semente + 1) % (2**32))
    return np.sort(fit), np.sort(temp), np.sort(cefc)


def _internas(tr: np.ndarray, y: np.ndarray, k_in: int, semente: int):
    skf = StratifiedKFold(n_splits=k_in, shuffle=True, random_state=semente % (2**32))
    return [(np.sort(tr[a]), np.sort(tr[b])) for a, b in skf.split(tr, y[tr])]


def particao_externa(dobra_col: np.ndarray, y: np.ndarray, k: int, k_in: int,
                     semente: int) -> ParticaoExterna:
    te = np.flatnonzero(dobra_col == k)
    tr = np.flatnonzero(dobra_col != k)
    fit, temp, cefc = _holdout(tr, y, semente_estavel("holdout", semente, k))
    internas = _internas(tr, y, k_in, semente_estavel("interna", semente, k))
    p = ParticaoExterna(k, te, tr, fit, temp, cefc, internas)
    p.verificar(len(y))
    return p


def particao_operacao(y: np.ndarray, k_in: int, semente: int) -> ParticaoExterna:
    """Modelo de operação: a base inteira no papel de treino externo (sem teste)."""
    tr = np.arange(len(y))
    fit, temp, cefc = _holdout(tr, y, semente_estavel("holdout", semente, "operacao"))
    internas = _internas(tr, y, k_in, semente_estavel("interna", semente, "operacao"))
    p = ParticaoExterna(0, np.array([], dtype=int), tr, fit, temp, cefc, internas)
    p.verificar(len(y))
    return p
