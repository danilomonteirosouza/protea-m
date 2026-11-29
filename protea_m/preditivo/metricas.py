"""Métricas da Fundamentação Teórica (seção de métricas de avaliação)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

N_BINS_ECE = 15
EPS_LOG = 1e-15
NIVEIS = np.arange(1, 8)


def ece(confianca: np.ndarray, acerto: np.ndarray, bins: int = N_BINS_ECE) -> float:
    """ECE com B intervalos de largura igual em [0, 1] (Eq. ece)."""
    confianca = np.asarray(confianca, float)
    acerto = np.asarray(acerto, float)
    bordas = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(confianca, bordas[1:-1], right=True), 0, bins - 1)
    total = len(confianca)
    erro = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            erro += m.sum() / total * abs(acerto[m].mean() - confianca[m].mean())
    return float(erro)


def confiabilidade(confianca, acerto, bins: int = N_BINS_ECE):
    """Pontos do diagrama de confiabilidade (conf(S_b), acc(S_b), |S_b|)."""
    confianca = np.asarray(confianca, float)
    acerto = np.asarray(acerto, float)
    bordas = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(confianca, bordas[1:-1], right=True), 0, bins - 1)
    linhas = []
    for b in range(bins):
        m = idx == b
        if m.any():
            linhas.append((b, bordas[b], bordas[b + 1], float(confianca[m].mean()),
                           float(acerto[m].mean()), int(m.sum())))
    return linhas


def metricas_ordinais(y: np.ndarray, P: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, int)
    P = np.asarray(P, float)
    yhat = np.argmax(P, axis=1) + 1
    py = P[np.arange(len(y)), y - 1]
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y - 1] = 1.0
    return {
        "acuracia": float(np.mean(yhat == y)),
        "acuracia_balanceada": float(balanced_accuracy_score(y, yhat)),
        "f1_macro": float(f1_score(y, yhat, labels=NIVEIS, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y, yhat, labels=NIVEIS)),
        "kappa_w": float(cohen_kappa_score(y, yhat, labels=NIVEIS, weights="quadratic")),
        "mae": float(np.mean(np.abs(yhat - y))),
        "acerto_pm1": float(np.mean(np.abs(yhat - y) <= 1)),
        "log_loss": float(-np.mean(np.log(np.clip(py, EPS_LOG, 1.0)))),
        "brier": float(np.mean(np.sum((P - Y) ** 2, axis=1))),
        "ece": ece(P.max(axis=1), yhat == y),
    }


def kappa_w(y, yhat) -> float:
    return float(cohen_kappa_score(np.asarray(y, int), np.asarray(yhat, int), labels=NIVEIS,
                                   weights="quadratic"))


def metricas_por_nivel(y, yhat) -> dict[str, list[float]]:
    p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=NIVEIS, zero_division=0)
    return {"precisao": p.tolist(), "recall": r.tolist(), "f1": f.tolist()}


def matriz_confusao(y, yhat) -> np.ndarray:
    return confusion_matrix(y, yhat, labels=NIVEIS)


def metricas_binarias(b: np.ndarray, f: np.ndarray) -> dict[str, float]:
    b = np.asarray(b, int)
    f = np.clip(np.asarray(f, float), 0.0, 1.0)
    bhat = (f >= 0.5).astype(int)
    conf = np.where(bhat == 1, f, 1.0 - f)
    return {
        "acuracia": float(np.mean(bhat == b)),
        "acuracia_balanceada": float(balanced_accuracy_score(b, bhat)),
        "f1": float(f1_score(b, bhat, zero_division=0)),
        "roc_auc": float(roc_auc_score(b, f)),
        "pr_auc": float(average_precision_score(b, f)),
        "brier": float(np.mean((f - b) ** 2)),
        "ece": ece(conf, bhat == b),
    }


def nll_media(y, P) -> float:
    y = np.asarray(y, int)
    return float(-np.mean(np.log(np.clip(np.asarray(P)[np.arange(len(y)), y - 1], EPS_LOG, 1.0))))
