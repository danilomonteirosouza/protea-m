"""Estatísticas da validação clínica (Metodologia, "Análise dos dados")."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats

N_NIVEIS = 7
SEMENTE_BOOTSTRAP = 20261128
B_BOOTSTRAP = 2000


# ----------------------------------------------------------------- concordância ordinal
def matriz_confusao(ref: Sequence[int], pred: Sequence[int], k: int = N_NIVEIS) -> np.ndarray:
    m = np.zeros((k, k), dtype=int)
    for a, b in zip(ref, pred):
        m[int(a) - 1, int(b) - 1] += 1
    return m


def kappa_ponderado(a: Sequence[int], b: Sequence[int], k: int = N_NIVEIS, pesos: str = "quadratico") -> float:
    """κ_w de Cohen (1968): 1 − Σ w·O / Σ w·E, pesos quadráticos ou lineares."""
    O = matriz_confusao(a, b, k).astype(float)
    n = O.sum()
    if n == 0:
        return float("nan")
    i, j = np.indices((k, k))
    w = ((i - j) / (k - 1)) ** 2 if pesos == "quadratico" else np.abs(i - j) / (k - 1)
    E = np.outer(O.sum(1), O.sum(0)) / n
    den = (w * E).sum()
    return float("nan") if den == 0 else float(1 - (w * O).sum() / den)


def kappa_cohen(a: Sequence, b: Sequence) -> float:
    a, b = list(map(str, a)), list(map(str, b))
    cats = sorted(set(a) | set(b))
    if not a:
        return float("nan")
    idx = {c: n for n, c in enumerate(cats)}
    O = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    n = O.sum()
    po = np.trace(O) / n
    pe = (O.sum(0) * O.sum(1)).sum() / n ** 2
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def acerto_1(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b)) <= 1))


def acuracia(a, b) -> float:
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def binario(niveis) -> np.ndarray:
    """Comunicação simbólica (V–VII) = 1."""
    return (np.asarray(niveis) >= 5).astype(int)


def acuracia_binaria(a, b) -> float:
    return acuracia(binario(a), binario(b))


def bootstrap_ic(funcao: Callable, *amostras, b: int = B_BOOTSTRAP, nivel: float = 0.95,
                 semente: int = SEMENTE_BOOTSTRAP) -> tuple[float, float, float]:
    """Estimativa e IC percentil por reamostragem das unidades (crianças) com reposição."""
    arrs = [np.asarray(x) for x in amostras]
    n = len(arrs[0])
    est = float(funcao(*arrs))
    if n < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(semente)
    vals = []
    for _ in range(b):
        idx = rng.integers(0, n, n)
        v = funcao(*[x[idx] for x in arrs])
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    a = (1 - nivel) / 2
    return est, float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def regra_h1(li: float, ls: float, limiar: float = 0.61) -> str:
    """H1: aceita se LI ≥ 0,61; rejeitada se LS < 0,61; inconclusiva nos demais casos."""
    if math.isnan(li) or math.isnan(ls):
        return "inconclusiva"
    if li >= limiar:
        return "aceita"
    if ls < limiar:
        return "rejeitada"
    return "inconclusiva"


def landis_koch(k: float) -> str:
    if math.isnan(k):
        return "indefinida"
    if k < 0:
        return "pobre"
    for lim, rot in ((0.20, "leve"), (0.40, "razoável"), (0.60, "moderada"), (0.80, "substancial")):
        if k <= lim:
            return rot
    return "quase perfeita"


# ----------------------------------------------------------------- calibração
def brier_binario(f, y) -> float:
    f, y = np.asarray(f, float), np.asarray(y, float)
    return float(np.mean((f - y) ** 2))


def brier_multiclasse(P, y, k: int = N_NIVEIS) -> float:
    P = np.asarray(P, float)
    Y = np.eye(k)[np.asarray(y, int) - 1]
    return float(np.mean(((P - Y) ** 2).sum(1)))


def ece_binario(f, y, n_bins: int = 15) -> float:
    """ECE com B = 15 intervalos de largura igual (mesma convenção do módulo preditivo)."""
    f, y = np.asarray(f, float), np.asarray(y, float)
    pred = (f >= 0.5).astype(int)
    conf = np.where(pred == 1, f, 1 - f)
    acerto = (pred == y).astype(float)
    bordas = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bordas[:-1], bordas[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acerto[m].mean() - conf[m].mean())
    return float(e)


def ece_topo(P, y, n_bins: int = 15) -> float:
    """ECE da tarefa ordinal pela confiança do nível previsto (top-label), B = 15."""
    P = np.asarray(P, float)
    y = np.asarray(y, int)
    pred = P.argmax(1) + 1
    conf = P.max(1)
    acerto = (pred == y).astype(float)
    bordas = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bordas[:-1], bordas[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acerto[m].mean() - conf[m].mean())
    return float(e)


def curva_confiabilidade(conf, acerto, n_bins: int = 10) -> list[dict]:
    conf, acerto = np.asarray(conf, float), np.asarray(acerto, float)
    out = []
    bordas = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(bordas[:-1], bordas[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "conf": float(conf[m].mean()),
                        "freq": float(acerto[m].mean())})
    return out


def bootstrap_diferenca(f: Callable, ref, a, b, **kw) -> tuple[float, float, float]:
    """Diferença pareada f(ref, b) − f(ref, a), com IC por bootstrap sobre as unidades."""
    return bootstrap_ic(lambda r, x, y: f(r, y) - f(r, x), ref, a, b, **kw)


# ----------------------------------------------------------------- descritivas
def mediana_iiq(x) -> tuple[float, float, float]:
    x = np.asarray([v for v in x if v == v], float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(x)), float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))


def wilcoxon_pareado(a, b, alternativa: str = "two-sided") -> dict:
    """Postos sinalizados de Wilcoxon sobre d = a − b; mediana [IIQ] e IC bootstrap da mediana de d."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = {"n": int(d.size), "mediana_diferenca": float(np.median(d)) if d.size else float("nan"),
           "iiq_diferenca": list(mediana_iiq(d)[1:]), "alternativa": alternativa}
    if d.size >= 2 and np.any(d != 0):
        r = stats.wilcoxon(a, b, alternative=alternativa)
        out.update(estatistica=float(r.statistic), p=float(r.pvalue))
    else:
        out.update(estatistica=float("nan"), p=float("nan"))
    _, li, ls = bootstrap_ic(lambda x, y: float(np.median(x - y)), a, b)
    out.update(ic95=[li, ls])
    return out


# ----------------------------------------------------------------- validade de conteúdo
def ivc_item(notas) -> float:
    """IVC_j = proporção de especialistas com nota 3 ou 4 (Lynn, 1986; Polit et al., 2007)."""
    n = np.asarray(notas, float)
    n = n[~np.isnan(n)]
    return float(np.mean(n >= 3)) if n.size else float("nan")


def kappa_modificado(ivc: float, n_especialistas: int) -> float:
    """κ* = (IVC_j − p_c) / (1 − p_c), p_c = C(N, A)·0,5^N (Polit, Beck e Owen, 2007)."""
    N = int(n_especialistas)
    A = int(round(ivc * N))
    pc = math.comb(N, A) * 0.5 ** N
    return float("nan") if pc == 1 else float((ivc - pc) / (1 - pc))


# ----------------------------------------------------------------- caso único
def nap(a, b) -> float:
    """NAP (Parker e Vannest, 2009): P(B > A) + 0,5·P(B = A) sobre todos os pares."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    d = b[None, :] - a[:, None]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def pnd(a, b, aumento: bool = True) -> float:
    """PND: % de pontos da fase B que superam o máximo (ou ficam abaixo do mínimo) da fase A."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(100 * (np.mean(b > a.max()) if aumento else np.mean(b < a.min())))


def _s_kendall_serie(x) -> float:
    x = np.asarray(x, float)
    return float(sum(np.sign(x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x))))


def tau_u(a, b, alfa_tendencia: float = 0.05) -> dict:
    """Tau-U (Parker et al., 2011).

    Tau(A×B) = S_AB / (n_A·n_B). Quando a tendência da linha de base é significativa
    (τ de Kendall de A com o tempo, p < α), aplica-se a correção: (S_AB − S_A) / (n_A·n_B).
    p-valor por aproximação normal de S com Var(S_AB) = n_A·n_B·(N+1)/3 e
    Var(S_A) = n_A(n_A−1)(2n_A+5)/18, somadas quando há correção.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return {"tau_u": float("nan"), "p": float("nan"), "corrigido": False}
    d = b[None, :] - a[:, None]
    s_ab = float((d > 0).sum() - (d < 0).sum())
    var = na * nb * (na + nb + 1) / 3
    corrigido, p_tend = False, float("nan")
    if na >= 3 and np.ptp(a) > 0:
        tau_a, p_tend = stats.kendalltau(np.arange(na), a)
        corrigido = bool(p_tend < alfa_tendencia)
    s = s_ab
    if corrigido:
        s -= _s_kendall_serie(a)
        var += na * (na - 1) * (2 * na + 5) / 18
    z = s / math.sqrt(var) if var > 0 else float("nan")
    p = float(2 * (1 - stats.norm.cdf(abs(z)))) if z == z else float("nan")
    return {"tau_u": s / (na * nb), "p": p, "corrigido": corrigido, "p_tendencia_A": float(p_tend)}


def bc_smd(dados: list[dict]) -> dict:
    """Diferença média padronizada entre casos (Hedges, Pustejovsky e Shadish, 2012/2013), aproximada.

    Modelo de interceptos aleatórios por caso: y = β0 + β1·fase_B + η_caso + ε; δ = β1/√(τ² + σ²),
    estimado por REML (statsmodels), com a correção de pequenas amostras J(ν) usando ν = m − 1
    (m = número de casos). É uma aproximação: o valor final deve ser conferido com o pacote R
    ``scdhlm`` (função ``g_mlm``), para o qual :func:`exportar_scdhlm` grava os dados.
    """
    import pandas as pd
    import statsmodels.formula.api as smf

    df = pd.DataFrame(dados)
    df = df[df["fase"].isin(["A", "B"])].copy()
    m = df["participante"].nunique()
    if m < 3:
        return {"bc_smd": float("nan"), "motivo": "menos de 3 casos", "casos": int(m)}
    df["trat"] = (df["fase"] == "B").astype(int)
    try:
        ajuste = smf.mixedlm("ppc ~ trat", df, groups=df["participante"]).fit(reml=True)
        b1 = float(ajuste.params["trat"])
        tau2 = float(ajuste.cov_re.iloc[0, 0])
        s2 = float(ajuste.scale)
        delta = b1 / math.sqrt(tau2 + s2)
        nu = m - 1
        J = 1 - 3 / (4 * nu - 1)
        return {"bc_smd": delta * J, "delta": delta, "beta1": b1, "tau2": tau2, "sigma2": s2, "casos": int(m),
                "nu_aproximado": nu, "observacao": "conferir com scdhlm::g_mlm"}
    except Exception as e:
        return {"bc_smd": float("nan"), "motivo": f"{type(e).__name__}: {e}", "casos": int(m)}
