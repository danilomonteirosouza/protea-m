"""Validação cruzada aninhada de todos os modelos (Seção de protocolo experimental).

Para cada dobra externa k e modelo:
1. seleção de theta* por K_in = 3 dobras internas estratificadas em D_tr, pelo kappa ponderado
   quadrático médio (decisão 2 do contrato), com padronização reajustada em cada divisão interna;
2. ajuste final em D_fit com theta* (padronização ajustada só em D_fit);
3. calibração em D_temp (temperatura da ELM; Platt da SVM linear);
4. predição do teste (700 registros).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .comparadores import ELMModelo, especificacoes
from .dados import BaseMarsoch
from .elm import probas_grade
from .metricas import kappa_w
from .particoes import ParticaoExterna


def grade_temperatura(cfg: dict) -> np.ndarray:
    g = cfg["temperatura"]
    return np.round(np.arange(g["min"], g["max"] + 1e-9, g["passo"]), 6)


# --------------------------- seleção interna ---------------------------------

def _tarefa_elm(X, y, idx_tr, idx_va, L, ativ, lams, epss, Ms, semente):
    with threadpool_limits(1):
        sc = StandardScaler().fit(X[idx_tr])
        Xtr, Xva = sc.transform(X[idx_tr]), sc.transform(X[idx_va])
        out = probas_grade(Xtr, y[idx_tr], Xva, L, ativ, lams, epss, max(Ms), semente)
        res = {}
        for i, lam in enumerate(lams):
            for j, eps in enumerate(epss):
                for M in Ms:
                    P = out[i, j, :M].mean(axis=0)
                    res[(lam, eps, M)] = kappa_w(y[idx_va], np.argmax(P, axis=1) + 1)
        return L, ativ, res


def selecionar_elm(base: BaseMarsoch, part: ParticaoExterna, cfg: dict, semente: int, n_jobs: int):
    g = cfg["grades"]["elm"]
    Ls, ativs, lams, epss, Ms = g["L"], g["ativ"], g["lam"], g["eps"], g["M"]
    tarefas = [(L, a, i) for L in Ls for a in ativs for i in range(len(part.internas))]
    saida = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_tarefa_elm)(base.X, base.y, part.internas[i][0], part.internas[i][1], L, a,
                             lams, epss, Ms, semente)
        for (L, a, i) in sorted(tarefas, key=lambda t: -t[0]))
    acum: dict[tuple, list[float]] = {}
    for L, a, res in saida:
        for (lam, eps, M), v in res.items():
            acum.setdefault((L, a, lam, M, eps), []).append(v)
    tabela = []
    for L in Ls:
        for a in ativs:
            for lam in lams:
                for M in Ms:
                    for eps in epss:
                        vals = acum[(L, a, lam, M, eps)]
                        tabela.append({"config": {"L": L, "ativ": a, "lam": lam, "M": M, "eps": eps},
                                       "kappa_w_interno": float(np.mean(vals)),
                                       "kappa_w_por_interna": [float(v) for v in vals]})
    return tabela


def _tarefa_generica(chave, cfg, grade_T, X, y, idx_tr, idx_va, p, semente):
    with threadpool_limits(1):
        esp = especificacoes(cfg, grade_T)[chave]
        sc = StandardScaler().fit(X[idx_tr])
        m = esp.construir(p, semente).fit(sc.transform(X[idx_tr]), y[idx_tr])
        return kappa_w(y[idx_va], m.classe_selecao(sc.transform(X[idx_va])))


def selecionar_generico(chave, base, part, cfg, semente, n_jobs):
    grade_T = grade_temperatura(cfg)
    esp = especificacoes(cfg, grade_T)[chave]
    confs = esp.configuracoes()
    tarefas = [(ci, i) for ci in range(len(confs)) for i in range(len(part.internas))]
    vals = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_tarefa_generica)(chave, cfg, grade_T, base.X, base.y, part.internas[i][0],
                                  part.internas[i][1], confs[ci], semente)
        for ci, i in tarefas)
    por = {}
    for (ci, i), v in zip(tarefas, vals):
        por.setdefault(ci, []).append(v)
    return [{"config": confs[ci], "kappa_w_interno": float(np.mean(por[ci])),
             "kappa_w_por_interna": [float(v) for v in por[ci]]} for ci in range(len(confs))]


def escolher(tabela: list[dict]) -> dict:
    """argmax do kappa_w interno médio; empate -> primeira configuração na ordem da grade."""
    melhor = max(range(len(tabela)), key=lambda i: (tabela[i]["kappa_w_interno"], -i))
    return dict(tabela[melhor]["config"])


# ----------------------------- ajuste final ----------------------------------

def _medir_inferencia(fn, X, repeticoes: int) -> tuple[np.ndarray, float]:
    tempos = []
    P = None
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        P = fn(X)
        tempos.append(time.perf_counter() - t0)
    return P, float(np.median(tempos))


def ajustar_final(chave: str, base: BaseMarsoch, part: ParticaoExterna, cfg: dict, theta: dict,
                  semente: int) -> dict:
    grade_T = grade_temperatura(cfg)
    esp = especificacoes(cfg, grade_T)[chave]
    rep = int(cfg.get("custo", {}).get("repeticoes_inferencia", 5))
    out: dict = {"modelo": chave, "dobra": part.dobra, "theta": theta}
    with threadpool_limits(int(cfg.get("custo", {}).get("threads", 1))):
        if chave == "regra_proc":
            m = esp.construir({}, semente)
            out["tempo_treino_s"] = 0.0
            if len(part.te):
                P, t = _medir_inferencia(m.proba, base.proc_total[part.te], rep)
                out["P_teste"] = P
                out["tempo_inferencia_s"] = t
            return out
        sc = StandardScaler().fit(base.X[part.fit])
        Xfit, Xtemp = sc.transform(base.X[part.fit]), sc.transform(base.X[part.temp])
        t0 = time.perf_counter()
        m = esp.construir(theta, semente).fit(Xfit, base.y[part.fit])
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        info_cal = m.calibrar(Xtemp, base.y[part.temp])
        t_cal = time.perf_counter() - t0
        out.update({"tempo_ajuste_s": t_fit, "tempo_calibracao_s": t_cal,
                    "tempo_treino_s": t_fit + t_cal, "calibracao": info_cal,
                    "scaler_mean": sc.mean_.copy(), "scaler_scale": sc.scale_.copy()})
        if isinstance(m, ELMModelo):
            out["elm_arrays"] = m.ens.para_arrays()
            out["elm_meta"] = {"L": m.ens.L, "ativ": m.ens.ativ, "lam": m.ens.lam, "M": m.ens.M,
                               "eps": m.ens.eps, "semente_base": m.ens.semente_base, "T": m.ens.T}
            Xt = sc.transform(base.X[part.temp])
            out["nll_temp_T1"] = float(-np.sum(np.log(np.maximum(
                m.proba_nao_calibrada(Xt)[np.arange(len(Xt)), base.y[part.temp] - 1], 1e-300))))
        if len(part.te):
            Xte = sc.transform(base.X[part.te])
            P, t = _medir_inferencia(m.proba, Xte, rep)
            out["P_teste"] = P
            out["tempo_inferencia_s"] = t
            if isinstance(m, ELMModelo):
                out["P_teste_nao_calibrada"] = m.proba_nao_calibrada(Xte)
    return out


def executar_modelo_dobra(chave, base, part, cfg, semente, n_jobs, logger=None) -> dict:
    t0 = time.time()
    if chave == "elm":
        tabela = selecionar_elm(base, part, cfg, semente, n_jobs)
    elif chave == "regra_proc":
        tabela = [{"config": {}, "kappa_w_interno": float("nan"), "kappa_w_por_interna": []}]
    else:
        tabela = selecionar_generico(chave, base, part, cfg, semente, n_jobs)
    t_sel = time.time() - t0
    theta = escolher(tabela) if chave != "regra_proc" else {}
    res = ajustar_final(chave, base, part, cfg, theta, semente)
    res["tabela_selecao"] = tabela
    res["tempo_selecao_s"] = t_sel
    res["idx_teste"] = part.te
    res["ids_teste"] = base.ids[part.te]
    if logger:
        logger.info(f"modelo={chave} dobra={part.dobra} theta={theta} "
                    f"selecao={t_sel:.1f}s treino={res.get('tempo_treino_s', 0):.3f}s")
    return res


def salvar_pickle(obj, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(caminho)


def ler_pickle(caminho: Path):
    with open(caminho, "rb") as fh:
        return pickle.load(fh)
