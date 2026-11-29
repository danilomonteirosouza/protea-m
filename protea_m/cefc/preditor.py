"""Preditor binário do CEFC: f(x) = p5 + p6 + p7 da distribuição calibrada (Eq. f_binaria).

Adapta o ensemble de ELMs congelado à interface ``dependable_xai.contracts.Predictor``
(``predict_proba(X)[:, 1] = f(x)``). As consultas são vetorizadas em lote; o backend
``torch`` (GPU, float32) é opcional e só acelera o produto matricial.
"""
from __future__ import annotations

import numpy as np
from dependable_xai.contracts import Predictor

from protea_m.preditivo.elm import (
    ELU_ALPHA,
    LEAKY_ALPHA,
    SELU_ALPHA,
    SELU_LAMBDA,
    ativacao,
)


class PreditorBinarioELM(Predictor):
    def __init__(self, W: np.ndarray, b: np.ndarray, B: np.ndarray, ativ: str, T: float,
                 backend: str = "numpy", lote: int = 4096, device: str = "cuda:0"):
        self.W = np.asarray(W, float)       # (M, L, d)
        self.b = np.asarray(b, float)       # (M, L)
        self.B = np.asarray(B, float)       # (M, L, C)
        self.ativ = ativ
        self.T = float(T)
        self.backend = backend
        self.lote = int(lote)
        self.device = device
        self._torch = None
        if backend == "torch":
            import torch
            self._torch = torch
            self._Wt = torch.as_tensor(self.W, dtype=torch.float32, device=device)
            self._bt = torch.as_tensor(self.b, dtype=torch.float32, device=device)
            self._Bt = torch.as_tensor(self.B, dtype=torch.float32, device=device)

    @classmethod
    def de_checkpoint(cls, res: dict, **kw) -> PreditorBinarioELM:
        a, m = res["elm_arrays"], res["elm_meta"]
        return cls(a["W"], a["b"], a["B"], m["ativ"], m["T"], **kw)

    def fit(self, X, y):  # o preditor é congelado: o CEFC nunca o reajusta
        raise RuntimeError("preditor congelado")

    # --- distribuição calibrada sobre 7 níveis ---
    def proba7(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[None, :]
        if len(X) == 0:
            return np.zeros((0, self.B.shape[2]))
        if self.backend == "torch":
            return np.concatenate([self._proba7_torch(X[i:i + self.lote])
                                   for i in range(0, len(X), self.lote)])
        return np.concatenate([self._proba7_np(X[i:i + self.lote])
                               for i in range(0, len(X), self.lote)])

    def _proba7_np(self, X):
        M = self.W.shape[0]
        P = np.zeros((len(X), self.B.shape[2]))
        for m in range(M):
            S = ativacao(self.ativ, X @ self.W[m].T + self.b[m]) @ self.B[m]
            S -= S.max(axis=1, keepdims=True)
            E = np.exp(S)
            P += E / E.sum(axis=1, keepdims=True)
        P /= M
        z = np.log(np.maximum(P, 1e-300)) / self.T
        z -= z.max(axis=1, keepdims=True)
        E = np.exp(z)
        return E / E.sum(axis=1, keepdims=True)

    def _ativ_torch(self, Z):
        t = self._torch
        a = self.ativ
        if a == "relu":
            return t.relu(Z)
        if a == "leaky_relu":
            return t.nn.functional.leaky_relu(Z, LEAKY_ALPHA)
        if a == "elu":
            return t.nn.functional.elu(Z, ELU_ALPHA)
        if a == "selu":
            return SELU_LAMBDA * t.where(Z >= 0, Z, SELU_ALPHA * t.expm1(t.clamp(Z, max=0.0)))
        if a == "swish":
            return Z * t.sigmoid(Z)
        raise KeyError(a)

    def _proba7_torch(self, X):
        t = self._torch
        # Um membro por vez: o pico de memória fica em n x L (evita paginação da memória da GPU
        # quando vários processos compartilham a placa).
        with t.inference_mode():
            Xt = t.as_tensor(X, dtype=t.float32, device=self.device)
            P = t.zeros((Xt.shape[0], self._Bt.shape[2]), dtype=t.float32, device=self.device)
            for m in range(self._Wt.shape[0]):
                H = self._ativ_torch(t.addmm(self._bt[m], Xt, self._Wt[m].T))
                P += t.softmax(H @ self._Bt[m], dim=1)
            P /= self._Wt.shape[0]
            z = t.log(t.clamp(P, min=1e-30)) / self.T
            return t.softmax(z, dim=1).double().cpu().numpy()

    def f(self, X: np.ndarray) -> np.ndarray:
        return self.proba7(X)[:, 4:7].sum(axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        f = np.clip(self.f(X), 0.0, 1.0)
        return np.column_stack([1.0 - f, f])

    def mean_positive_probability(self, reference: np.ndarray) -> float:
        return float(np.mean(self.f(reference)))
