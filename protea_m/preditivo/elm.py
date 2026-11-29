"""Ensemble de Extreme Learning Machines, exatamente como na Metodologia da tese.

- Camada oculta com W (L x d) e b (L) sorteados uma única vez e fixos (Eq. elm_hidden).
- Rótulos one-hot suavizados por label smoothing (Eq. label_smoothing).
- Pesos de saída por ridge em forma fechada B = (H^T H + lambda I)^-1 H^T Y~ (Eq. ridge_closed_form).
- Probabilidades por softmax dos escores z = h(x)^T B (Eq. softmax_met).
- Ensemble: média aritmética das M distribuições (Eq. ensemble_mean); logits = log da média
  (Eq. ensemble_logits); temperature scaling por NLL em D_temp, busca em grade (Eq. temp_opt).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

N_CLASSES = 7
SELU_LAMBDA = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772
LEAKY_ALPHA = 0.01
ELU_ALPHA = 1.0


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def ativacao(nome: str, z: np.ndarray) -> np.ndarray:
    if nome == "relu":
        return np.maximum(z, 0.0)
    if nome == "leaky_relu":
        return np.where(z >= 0, z, LEAKY_ALPHA * z)
    if nome == "elu":
        return np.where(z >= 0, z, ELU_ALPHA * np.expm1(np.minimum(z, 0.0)))
    if nome == "selu":
        return SELU_LAMBDA * np.where(z >= 0, z, SELU_ALPHA * np.expm1(np.minimum(z, 0.0)))
    if nome == "swish":
        return z * _sigmoid(z)
    raise KeyError(f"ativação desconhecida: {nome}")


ATIVACOES = ("relu", "leaky_relu", "elu", "selu", "swish")


def semente_estavel(*tokens: object) -> int:
    payload = "\x1f".join(str(t) for t in tokens).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, C: int = N_CLASSES) -> np.ndarray:
    """y em 1..C -> matriz one-hot N x C."""
    y = np.asarray(y, dtype=int)
    Y = np.zeros((len(y), C), dtype=float)
    Y[np.arange(len(y)), y - 1] = 1.0
    return Y


def suavizar(Y: np.ndarray, eps: float) -> np.ndarray:
    """Label smoothing: (1-eps) y + eps/C (Eq. label_smoothing)."""
    C = Y.shape[1]
    return (1.0 - eps) * Y + eps / C


def sortear_camada(L: int, d: int, semente: int) -> tuple[np.ndarray, np.ndarray]:
    """W ~ N(0, 1/d) (L x d) e b ~ N(0, 1) (L); sorteados uma vez e mantidos fixos."""
    rng = np.random.default_rng(semente)
    W = rng.normal(0.0, 1.0 / np.sqrt(d), size=(L, d))
    b = rng.normal(0.0, 1.0, size=L)
    return W, b


@dataclass
class ELM:
    L: int
    ativ: str
    lam: float
    semente: int
    W: np.ndarray | None = None
    b: np.ndarray | None = None
    B: np.ndarray | None = None

    def oculta(self, X: np.ndarray) -> np.ndarray:
        return ativacao(self.ativ, X @ self.W.T + self.b)

    def fit(self, X: np.ndarray, Y_suave: np.ndarray) -> "ELM":
        self.W, self.b = sortear_camada(self.L, X.shape[1], self.semente)
        H = self.oculta(X)
        A = H.T @ H + self.lam * np.eye(self.L)
        self.B = np.linalg.solve(A, H.T @ Y_suave)  # Eq. ridge_closed_form
        return self

    def escores(self, X: np.ndarray) -> np.ndarray:
        return self.oculta(X) @ self.B

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.escores(X))


@dataclass
class EnsembleELM:
    """Ensemble de M ELMs com temperatura T (T=1 antes da calibração)."""

    L: int
    ativ: str
    lam: float
    M: int
    eps: float
    semente_base: int
    T: float = 1.0
    membros: list[ELM] = field(default_factory=list)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleELM":
        Yt = suavizar(one_hot(y), self.eps)
        self.membros = [
            ELM(self.L, self.ativ, self.lam, semente_estavel("elm", self.semente_base, m)).fit(X, Yt)
            for m in range(self.M)
        ]
        return self

    def proba_nao_calibrada(self, X: np.ndarray) -> np.ndarray:
        P = np.zeros((len(X), N_CLASSES))
        for m in self.membros:
            P += m.predict_proba(X)
        return P / len(self.membros)  # Eq. ensemble_mean

    def logits(self, X: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(self.proba_nao_calibrada(X), 1e-300))  # Eq. ensemble_logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.logits(X) / self.T)  # Eq. temp_softmax

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1) + 1

    def calibrar_temperatura(self, X_temp: np.ndarray, y_temp: np.ndarray, grade: np.ndarray) -> dict:
        """T* = argmin NLL em D_temp por busca em grade (Eq. temp_opt)."""
        z = self.logits(X_temp)
        T, nll = ajustar_temperatura(z, y_temp, grade)
        self.T = float(T)
        return {"T": self.T, "nll_temp": float(nll)}

    # Exportação compacta (modelo de operação)
    def para_arrays(self) -> dict[str, np.ndarray]:
        return {
            "W": np.stack([m.W for m in self.membros]),
            "b": np.stack([m.b for m in self.membros]),
            "B": np.stack([m.B for m in self.membros]),
        }

    @classmethod
    def de_arrays(cls, meta: dict, arrays: dict) -> "EnsembleELM":
        ens = cls(L=int(meta["L"]), ativ=meta["ativ"], lam=float(meta["lam"]), M=int(meta["M"]),
                  eps=float(meta["eps"]), semente_base=int(meta["semente_base"]), T=float(meta["T"]))
        ens.membros = []
        for m in range(ens.M):
            e = ELM(ens.L, ens.ativ, ens.lam, semente_estavel("elm", ens.semente_base, m))
            e.W, e.b, e.B = arrays["W"][m], arrays["b"][m], arrays["B"][m]
            ens.membros.append(e)
        return ens


def nll(z: np.ndarray, y: np.ndarray, T: float) -> float:
    p = softmax(z / T)
    return float(-np.sum(np.log(np.maximum(p[np.arange(len(y)), np.asarray(y) - 1], 1e-300))))


def ajustar_temperatura(z: np.ndarray, y: np.ndarray, grade: np.ndarray) -> tuple[float, float]:
    valores = np.array([nll(z, y, float(T)) for T in grade])
    i = int(np.argmin(valores))  # primeiro mínimo na ordem da grade
    return float(grade[i]), float(valores[i])


# ---------------------------------------------------------------------------
# Busca em grade rápida para a validação cruzada interna.
# Para cada (L, g, membro) calcula-se uma única vez a decomposição espectral de
# H^T H = V diag(s) V^T; então, para todo (lambda, eps),
#   B = V diag(1/(s+lambda)) V^T H^T [(1-eps) Y + eps/C 1 1^T],
# que é algebricamente idêntico à Eq. ridge_closed_form (teste unitário).
# ---------------------------------------------------------------------------

def probas_grade(X_tr, y_tr, X_va, L, ativ, lams, epss, M_max, semente_base):
    """Retorna array (n_lam, n_eps, M_max, n_va, C) com as probabilidades por membro."""
    Y = one_hot(y_tr)
    C = Y.shape[1]
    out = np.empty((len(lams), len(epss), M_max, len(X_va), C))
    for m in range(M_max):
        W, b = sortear_camada(L, X_tr.shape[1], semente_estavel("elm", semente_base, m))
        H = ativacao(ativ, X_tr @ W.T + b)
        Hv = ativacao(ativ, X_va @ W.T + b)
        s, V = np.linalg.eigh(H.T @ H)
        s = np.maximum(s, 0.0)
        P = V.T @ (H.T @ Y)            # L x C
        q = V.T @ H.sum(axis=0)        # L
        G = Hv @ V                     # n_va x L
        for i, lam in enumerate(lams):
            A = G / (s + lam)
            AP = A @ P
            Aq = A @ q
            for j, eps in enumerate(epss):
                Z = (1.0 - eps) * AP + (eps / C) * Aq[:, None]
                out[i, j, m] = softmax(Z)
    return out
