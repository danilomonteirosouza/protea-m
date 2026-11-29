"""Modelos de comparação (decisão 1 do contrato), todos no mesmo protocolo de CV aninhada.

Cada modelo produz uma distribuição sobre os 7 níveis; a probabilidade binária é
f = p5 + p6 + p7 (Eq. f_binaria), igual para todos os modelos.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .dados import nivel_regra_proc
from .elm import N_CLASSES, EnsembleELM

NOMES_MODELOS = {
    "elm": "Ensemble de ELMs",
    "svm_linear": "SVM linear",
    "knn": "kNN",
    "arvore": "Árvore de decisão",
    "reg_logistica": "Regressão logística multinomial",
    "random_forest": "Random forest",
    "hist_gb": "HistGradientBoosting",
    "frank_hall": "Ordinal Frank & Hall (reg. logística)",
    "regra_proc": "Regra PROC (sem treino)",
}
NOMES_TEX = {
    "elm": r"\textit{Ensemble} de ELMs",
    "svm_linear": "SVM linear",
    "knn": r"$k$NN",
    "arvore": "Árvore de decisão",
    "reg_logistica": "Regressão logística multinomial",
    "random_forest": r"\textit{Random forest}",
    "hist_gb": r"\textit{HistGradientBoosting}",
    "frank_hall": r"Ordinal (Frank \& Hall)",
    "regra_proc": "Regra PROC",
}


def _proba7(est, X) -> np.ndarray:
    P = est.predict_proba(X)
    out = np.zeros((len(X), N_CLASSES))
    for j, c in enumerate(est.classes_):
        out[:, int(c) - 1] = P[:, j]
    return out


class Modelo:
    """Interface: fit(X, y) em D_fit; calibrar(X_temp, y_temp) opcional; proba(X) -> (n, 7)."""

    def fit(self, X, y):
        raise NotImplementedError

    def calibrar(self, X_temp, y_temp) -> dict:
        return {}

    def proba(self, X) -> np.ndarray:
        raise NotImplementedError

    def classe_selecao(self, X) -> np.ndarray:
        """Classe usada na seleção interna (argmax da saída do ajuste)."""
        return np.argmax(self.proba(X), axis=1) + 1


class SklearnProba(Modelo):
    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def proba(self, X):
        return _proba7(self.est, X)


class SVMPlatt(Modelo):
    """SVM linear; escores convertidos em probabilidades por Platt scaling ajustado em D_temp."""

    def __init__(self, C: float, semente: int):
        self.svc = LinearSVC(C=C, max_iter=50000, dual=False, random_state=semente % (2**32))
        self.cal = None

    def fit(self, X, y):
        self.svc.fit(X, y)
        return self

    def calibrar(self, X_temp, y_temp):
        self.cal = CalibratedClassifierCV(FrozenEstimator(self.svc), method="sigmoid")
        self.cal.fit(X_temp, y_temp)
        return {"platt": "sigmoid um-contra-todos em D_temp"}

    def classe_selecao(self, X):
        return self.svc.predict(X).astype(int)

    def proba(self, X):
        if self.cal is None:
            raise RuntimeError("SVM sem Platt: chame calibrar() em D_temp")
        return _proba7(self.cal, X)


class FrankHall(Modelo):
    """Frank & Hall (2001): K-1 classificadores binários P(y > k) com regressão logística."""

    def __init__(self, C: float):
        self.C = C
        self.modelos: list[LogisticRegression] = []

    def fit(self, X, y):
        self.modelos = [LogisticRegression(C=self.C, max_iter=5000).fit(X, (y > k).astype(int))
                        for k in range(1, N_CLASSES)]
        return self

    def proba(self, X):
        maior = np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos])  # P(y>k), k=1..6
        P = np.empty((len(X), N_CLASSES))
        P[:, 0] = 1.0 - maior[:, 0]
        for k in range(1, N_CLASSES - 1):
            P[:, k] = maior[:, k - 1] - maior[:, k]
        P[:, -1] = maior[:, -1]
        P = np.clip(P, 0.0, None)
        s = P.sum(axis=1, keepdims=True)
        return P / np.where(s > 0, s, 1.0)


class RegraPROC(Modelo):
    """Pontuação total do PROC -> nível pela Tabela de cruzamento (sem treino).

    Recebe o vetor de pontuações PROC em vez de X; a distribuição é degenerada (one-hot).
    """

    def fit(self, X, y):
        return self

    def proba(self, proc_total):
        niveis = nivel_regra_proc(np.asarray(proc_total).reshape(-1))
        P = np.zeros((len(niveis), N_CLASSES))
        P[np.arange(len(niveis)), niveis - 1] = 1.0
        return P


class ELMModelo(Modelo):
    def __init__(self, L, ativ, lam, M, eps, semente_base, grade_T):
        self.ens = EnsembleELM(L=L, ativ=ativ, lam=lam, M=M, eps=eps, semente_base=semente_base)
        self.grade_T = np.asarray(grade_T, float)

    def fit(self, X, y):
        self.ens.fit(X, y)
        return self

    def calibrar(self, X_temp, y_temp):
        return self.ens.calibrar_temperatura(X_temp, y_temp, self.grade_T)

    def proba(self, X):
        return self.ens.predict_proba(X)

    def proba_nao_calibrada(self, X):
        return self.ens.proba_nao_calibrada(X)


@dataclass
class EspecModelo:
    chave: str
    grade: dict[str, list[Any]]
    construir: Callable[[dict, int], Modelo]

    def configuracoes(self) -> list[dict]:
        if not self.grade:
            return [{}]
        chaves = list(self.grade)
        return [dict(zip(chaves, v)) for v in itertools.product(*[self.grade[c] for c in chaves])]


def _none(v):
    return None if v in ("None", None) else v


def especificacoes(cfg: dict, grade_T) -> dict[str, EspecModelo]:
    g = {k: {} for k in NOMES_MODELOS}
    g.update(cfg["grades"])
    return {
        "elm": EspecModelo("elm", g["elm"], lambda p, s: ELMModelo(
            int(p["L"]), p["ativ"], float(p["lam"]), int(p["M"]), float(p["eps"]), s, grade_T)),
        "svm_linear": EspecModelo("svm_linear", g["svm_linear"],
                                  lambda p, s: SVMPlatt(float(p["C"]), s)),
        "knn": EspecModelo("knn", g["knn"], lambda p, s: SklearnProba(KNeighborsClassifier(
            n_neighbors=int(p["k"]), metric=p["metrica"]))),
        "arvore": EspecModelo("arvore", g["arvore"], lambda p, s: SklearnProba(DecisionTreeClassifier(
            max_depth=_none(p["max_depth"]), criterion=p["criterio"], random_state=s % (2**32)))),
        "reg_logistica": EspecModelo("reg_logistica", g["reg_logistica"], lambda p, s: SklearnProba(
            LogisticRegression(C=float(p["C"]), max_iter=5000))),
        "random_forest": EspecModelo("random_forest", g["random_forest"], lambda p, s: SklearnProba(
            RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=_none(p["max_depth"]),
                                   max_features=p["max_features"], random_state=s % (2**32),
                                   n_jobs=1))),
        "hist_gb": EspecModelo("hist_gb", g["hist_gb"], lambda p, s: SklearnProba(
            HistGradientBoostingClassifier(learning_rate=float(p["learning_rate"]),
                                           max_leaf_nodes=int(p["max_leaf_nodes"]),
                                           max_iter=int(p["max_iter"]),
                                           l2_regularization=float(p["l2"]),
                                           early_stopping=False, random_state=s % (2**32)))),
        "frank_hall": EspecModelo("frank_hall", g["frank_hall"], lambda p, s: FrankHall(float(p["C"]))),
        "regra_proc": EspecModelo("regra_proc", {}, lambda p, s: RegraPROC()),
    }
