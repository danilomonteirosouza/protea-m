"""Exportação de todas as saídas da seção 4.1 do contrato (valores.json, CSVs, tabelas .tex,
figuras .pdf, predicoes_teste.csv e manifesto.json). Nenhum número é digitado à mão: tudo é
calculado a partir dos checkpoints da execução."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..caminhos import publico
from .comparadores import NOMES_MODELOS, NOMES_TEX
from .dados import carregar_marsoch, sha256_arquivo
from .executar import RAIZ_REPO, caminho_dados, ckpt_preditivo, dir_saida
from .metricas import (
    confiabilidade,
    matriz_confusao,
    metricas_binarias,
    metricas_ordinais,
    metricas_por_nivel,
    nll_media,
)
from .protocolo import ler_pickle

ROMANOS = ["I", "II", "III", "IV", "V", "VI", "VII"]
MET_ORD = ["acuracia", "acuracia_balanceada", "f1_macro", "kappa", "kappa_w", "mae", "acerto_pm1",
           "log_loss", "brier", "ece"]
MET_BIN = ["acuracia", "acuracia_balanceada", "f1", "roc_auc", "pr_auc", "brier", "ece"]


def br(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "---"
    return f"{x:.{nd}f}".replace(".", ",")


def pm(m, s, nd=3) -> str:
    return f"{br(m, nd)} $\\pm$ {br(s, nd)}"


class Valores:
    def __init__(self):
        self.d: dict[str, dict] = {}

    def add(self, chave: str, valor, nd: int = 3, pct: bool = False):
        if valor is None or (isinstance(valor, float) and not np.isfinite(valor)):
            self.d[chave] = {"valor": None, "texto": "---"}
            return
        v = float(valor)
        if pct:
            self.d[chave] = {"valor": round(v * 100, nd), "texto": br(v * 100, nd)}
        else:
            self.d[chave] = {"valor": round(v, nd) if nd is not None else v,
                             "texto": br(v, nd) if nd is not None else str(v)}

    def add_int(self, chave: str, valor):
        self.d[chave] = {"valor": int(valor), "texto": f"{int(valor):,}".replace(",", ".")}

    def add_txt(self, chave: str, texto: str):
        self.d[chave] = {"valor": None, "texto": texto}


def tabular(colspec: str, cabecalho: list[str], linhas: list[list[str]], meio: list[int] | None = None) -> str:
    """Só o corpo da tabela (linhas entre \\midrule e \\bottomrule), conforme o layout do contrato v2;
    o cabeçalho vai como comentário LaTeX, só para conferência."""
    out = ["% colunas: " + " | ".join(cabecalho)]
    for i, linha in enumerate(linhas):
        if meio and i in meio:
            out.append("\\midrule")
        out.append(" & ".join(linha) + " \\\\")
    return "\n".join(out) + "\n"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "axes.formatter.use_locale": False})
    return plt


def virgula(*axs):
    """Marcas dos eixos com vírgula decimal (norma brasileira)."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for ax in axs:
        if ax.get_xscale() == "linear":
            ax.xaxis.set_major_formatter(f)
        if ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(f)


ESTILOS = [("-", "o", "0.0"), ("--", "s", "0.25"), (":", "^", "0.0"), ("-.", "D", "0.35"),
           ((0, (5, 1)), "v", "0.1"), ((0, (3, 1, 1, 1, 1, 1)), "P", "0.45"), ("-", "x", "0.55"),
           ("--", "*", "0.6"), (":", "h", "0.3")]


# =============================================================================
def carregar_preditivo(cfg) -> dict[str, list[dict]]:
    res = {}
    for m in cfg["modelos"]:
        lst = []
        for k in range(1, int(cfg["k_out"]) + 1):
            c = ckpt_preditivo(cfg, m, k)
            if c.exists():
                lst.append(ler_pickle(c))
        if len(lst) == int(cfg["k_out"]):
            res[m] = lst
    return res


def exportar_tudo(cfg: dict, logger, comando: str = "", so_manifesto: bool = False) -> str | None:
    out = dir_saida(cfg)
    (out / "tabelas").mkdir(parents=True, exist_ok=True)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    if so_manifesto:
        escrever_manifesto(cfg, out, comando, None)
        return None
    base = carregar_marsoch(caminho_dados(cfg))
    R = carregar_preditivo(cfg)
    V = Valores()
    if "elm" not in R:
        raise RuntimeError("etapa preditiva incompleta para a ELM")
    pred = exportar_preditivo(cfg, base, R, V, out)
    escolhido = None
    cefc_dir = out / "checkpoints" / "cefc"
    from protea_m.cefc.analise import ResultadosCEFC, carregar_blocos
    blocos = carregar_blocos(cefc_dir) if cefc_dir.exists() else []
    if blocos:
        rc = ResultadosCEFC(blocos, alpha=float(cfg["cefc"].get("alpha", 0.15)))
        escolhido = exportar_cefc(cfg, base, R, V, out, rc, pred)
    cols = ["id", "modelo", "dobra", "nivel_verdadeiro", "nivel_previsto"] + [f"p{c}" for c in range(1, 8)] + \
        ["f_binaria", "pred_binaria"] + [c for c in pred.columns if c.startswith("decisao_")]
    pred[cols].to_csv(out / "predicoes_teste.csv", index=False)
    (out / "valores.json").write_text(json.dumps(V.d, ensure_ascii=False, indent=1, sort_keys=True),
                                      encoding="utf-8")
    escrever_manifesto(cfg, out, comando, escolhido)
    logger.info(f"[exportar] {len(V.d)} valores; explicador adotado={escolhido}")
    return escolhido


# =============================================================================
ORDEM_MODELOS = ["elm", "reg_logistica", "random_forest", "hist_gb", "frank_hall", "svm_linear", "knn", "arvore",
                 "regra_proc"]


def exportar_preditivo(cfg, base, R, V: Valores, out: Path) -> pd.DataFrame:
    modelos = [m for m in ORDEM_MODELOS if m in R]
    b = base.b
    # ---------------- predições de teste (formato longo) ----------------
    linhas = []
    for m in modelos:
        for r in R[m]:
            P = r["P_teste"]
            idx = r["idx_teste"]
            df = pd.DataFrame(P, columns=[f"p{c}" for c in range(1, 8)])
            df.insert(0, "modelo", m)
            df.insert(1, "id", base.ids[idx])
            df.insert(2, "idx_base", idx)
            df.insert(3, "dobra", r["dobra"])
            df.insert(4, "nivel_verdadeiro", base.y[idx])
            df.insert(5, "nivel_previsto", np.argmax(P, axis=1) + 1)
            df["f_binaria"] = P[:, 4:7].sum(axis=1)
            df["binario_verdadeiro"] = b[idx]
            df["pred_binaria"] = (df["f_binaria"] >= 0.5).astype(int)
            linhas.append(df)
    pred = pd.concat(linhas, ignore_index=True)
    for m in modelos:
        n = (pred.modelo == m).sum()
        assert n == 3500 and pred[pred.modelo == m].id.nunique() == 3500, f"{m}: {n} predições"
    for r in R["elm"]:
        assert len(r["idx_teste"]) == 700
        V.add_int(f"particao.k{r['dobra']}.teste", len(r["idx_teste"]))
        p = r["particao"]
        for nome in ("fit", "temp", "cefc"):
            V.add_int(f"particao.k{r['dobra']}.{nome}", len(p[nome]))
        V.add_int(f"particao.k{r['dobra']}.teste_presimbolico", int((b[r["idx_teste"]] == 0).sum()))
        V.add_int(f"particao.k{r['dobra']}.teste_simbolico", int((b[r["idx_teste"]] == 1).sum()))

    # ---------------- métricas por dobra ----------------
    ord_rows, bin_rows = [], []
    for m in modelos:
        for r in R[m]:
            y, bb = base.y[r["idx_teste"]], b[r["idx_teste"]]
            P = r["P_teste"]
            ord_rows.append({"modelo": m, "dobra": r["dobra"], **metricas_ordinais(y, P)})
            bin_rows.append({"modelo": m, "dobra": r["dobra"], **metricas_binarias(bb, P[:, 4:7].sum(1))})
    Ord = pd.DataFrame(ord_rows)
    Bn = pd.DataFrame(bin_rows)
    Ord.to_csv(out / "csv" / "resultados_ordinal_por_dobra.csv", index=False)
    Bn.to_csv(out / "csv" / "resultados_binaria_por_dobra.csv", index=False)
    resumo_o = Ord.groupby("modelo")[MET_ORD].agg(["mean", "std"])
    resumo_b = Bn.groupby("modelo")[MET_BIN].agg(["mean", "std"])
    resumo_o.to_csv(out / "csv" / "resultados_ordinal.csv")
    resumo_b.to_csv(out / "csv" / "resultados_binaria.csv")
    for m in modelos:
        for met in MET_ORD:
            V.add(f"ordinal.{m}.{met}.media", resumo_o.loc[m, (met, "mean")])
            V.add(f"ordinal.{m}.{met}.dp", resumo_o.loc[m, (met, "std")])
        V.add(f"ordinal.{m}.acerto_pm1.media_pct", resumo_o.loc[m, ("acerto_pm1", "mean")], 1, pct=True)
        for met in MET_BIN:
            V.add(f"binaria.{m}.{met}.media", resumo_b.loc[m, (met, "mean")])
            V.add(f"binaria.{m}.{met}.dp", resumo_b.loc[m, (met, "std")])
    cols_d = ["acuracia", "acuracia_balanceada", "f1_macro", "kappa_w", "mae", "acerto_pm1"]
    lin = [[NOMES_TEX[m]] + [pm(resumo_o.loc[m, (k, "mean")], resumo_o.loc[m, (k, "std")]) for k in cols_d]
           for m in modelos]
    (out / "tabelas" / "resultados_ordinal.tex").write_text(tabular("", [
        "Modelo", "Acurácia", "Ac. bal.", "F1 macro", "kappa_w", "MAE", "+-1 nível"], lin), encoding="utf-8")
    lin = [[NOMES_TEX[m]] + [pm(resumo_o.loc[m, (k, "mean")], resumo_o.loc[m, (k, "std")])
                             for k in ("log_loss", "brier", "ece")] for m in modelos]
    (out / "tabelas" / "resultados_ordinal_prob.tex").write_text(
        tabular("", ["Modelo", "NLL", "Brier", "ECE"], lin), encoding="utf-8")
    cab = ["\\textbf{Modelo}", "\\textbf{Acurácia}", "\\textbf{Ac. bal.}", "\\textbf{F1}", "\\textbf{ROC-AUC}",
           "\\textbf{PR-AUC}", "\\textbf{Brier}", "\\textbf{ECE}"]
    lin = [[NOMES_TEX[m]] + [pm(resumo_b.loc[m, (k, "mean")], resumo_b.loc[m, (k, "std")]) for k in MET_BIN]
           for m in modelos]
    (out / "tabelas" / "resultados_binaria.tex").write_text(tabular("l" + "c" * 7, cab, lin), encoding="utf-8")

    # ---------------- por nível (ELM, 3.500 agregadas) + matriz de confusão ----------------
    pe = pred[pred.modelo == "elm"]
    pn = metricas_por_nivel(pe.nivel_verdadeiro, pe.nivel_previsto)
    pd.DataFrame(pn, index=ROMANOS).to_csv(out / "csv" / "resultados_por_nivel.csv")
    for i, rn in enumerate(ROMANOS):
        for met in ("precisao", "recall", "f1"):
            V.add(f"por_nivel.elm.{met}.{rn}", pn[met][i])
    lin = [[rot] + [br(v) for v in pn[k]] for k, rot in
           (("precisao", "Precisão"), ("recall", "\\textit{Recall}"), ("f1", "F1"))]
    (out / "tabelas" / "resultados_por_nivel.tex").write_text(
        tabular("l" + "c" * 7, ["\\textbf{Métrica}"] + [f"\\textbf{{{r}}}" for r in ROMANOS], lin),
        encoding="utf-8")
    cm = matriz_confusao(pe.nivel_verdadeiro, pe.nivel_previsto)
    pd.DataFrame(cm, index=ROMANOS, columns=ROMANOS).to_csv(out / "csv" / "matriz_confusao_elm.csv")
    for m in modelos:
        q = pred[pred.modelo == m]
        pd.DataFrame(matriz_confusao(q.nivel_verdadeiro, q.nivel_previsto), index=ROMANOS,
                     columns=ROMANOS).to_csv(out / "csv" / f"matriz_confusao_{m}.csv")
    fig_matriz_confusao(cm, out / "figuras" / "matriz_confusao_ordinal.pdf")
    # erros entre níveis adjacentes
    adj = {f"{ROMANOS[i]}-{ROMANOS[i + 1]}": int(cm[i, i + 1] + cm[i + 1, i]) for i in range(6)}
    for kk, v in adj.items():
        V.add_int(f"por_nivel.elm.confusao_adjacente.{kk}", v)
    V.add_int("por_nivel.elm.erros_total", int(cm.sum() - np.trace(cm)))
    V.add_int("por_nivel.elm.erros_distancia_maior_1", int(sum(cm[i, j] for i in range(7) for j in range(7)
                                                              if abs(i - j) > 1)))

    # ---------------- ROC binária ----------------
    fig_roc(pred, modelos, out / "figuras" / "roc_binaria.pdf", V)

    # ---------------- calibração (ELM) ----------------
    cal_rows = []
    for r in R["elm"]:
        y = base.y[r["idx_teste"]]
        P0, P1 = r["P_teste_nao_calibrada"], r["P_teste"]
        m0, m1 = metricas_ordinais(y, P0), metricas_ordinais(y, P1)
        cal_rows.append({"dobra": r["dobra"], "T": r["elm_meta"]["T"], "ece_antes": m0["ece"],
                         "ece_depois": m1["ece"], "brier_antes": m0["brier"], "brier_depois": m1["brier"],
                         "nll_antes": nll_media(y, P0), "nll_depois": nll_media(y, P1),
                         "acuracia_antes": m0["acuracia"], "acuracia_depois": m1["acuracia"]})
    C = pd.DataFrame(cal_rows)
    assert np.allclose(C.acuracia_antes, C.acuracia_depois), "temperatura alterou o argmax"
    C.to_csv(out / "csv" / "calibracao.csv", index=False)
    cols = ["T", "ece_antes", "ece_depois", "brier_antes", "brier_depois", "nll_antes", "nll_depois"]
    lin = [[str(int(r.dobra))] + [br(r[c], 2 if c == "T" else 3) for c in cols] for _, r in C.iterrows()]
    lin.append(["Média $\\pm$ DP"] + [pm(C[c].mean(), C[c].std(), 2 if c == "T" else 3) for c in cols])
    (out / "tabelas" / "calibracao.tex").write_text(tabular("c" * 8, [
        "\\textbf{Dobra}", "$\\boldsymbol{T^\\star}$", "\\textbf{ECE antes}", "\\textbf{ECE depois}",
        "\\textbf{Brier antes}", "\\textbf{Brier depois}", "\\textbf{NLL antes}", "\\textbf{NLL depois}"],
        lin, meio=[len(lin) - 1]), encoding="utf-8")
    for _, r in C.iterrows():
        for c in cols:
            V.add(f"calibracao.k{int(r.dobra)}.{c}", r[c], 2 if c == "T" else 3)
    for c in cols:
        V.add(f"calibracao.media.{c}", C[c].mean(), 2 if c == "T" else 3)
        V.add(f"calibracao.dp.{c}", C[c].std(), 2 if c == "T" else 3)
    V.add("calibracao.reducao_ece_pct", 1 - C.ece_depois.mean() / C.ece_antes.mean(), 1, pct=True)
    fig_confiabilidade(base, R["elm"], out / "figuras" / "diagrama_confiabilidade.pdf", out)

    # ---------------- hiperparâmetros ----------------
    exportar_hiperparametros(cfg, R, modelos, V, out)

    # ---------------- custo ----------------
    custo = []
    for m in modelos:
        for r in R[m]:
            custo.append({"modelo": m, "dobra": r["dobra"], "treino_s": r.get("tempo_treino_s", 0.0),
                          "selecao_s": r.get("tempo_selecao_s", 0.0),
                          "inferencia_ms_por_registro": 1000 * r["tempo_inferencia_s"] / len(r["idx_teste"]),
                          "vazao_registros_por_s": len(r["idx_teste"]) / max(r["tempo_inferencia_s"], 1e-12)})
    Cu = pd.DataFrame(custo)
    Cu.to_csv(out / "csv" / "custo_por_dobra.csv", index=False)
    cm_ = Cu.groupby("modelo").agg(["mean", "std"])
    cm_.to_csv(out / "csv" / "custo.csv")
    lin = []
    for m in modelos:
        lin.append([NOMES_TEX[m], "---" if m == "regra_proc" else
                    pm(cm_.loc[m, ("treino_s", "mean")], cm_.loc[m, ("treino_s", "std")], 3),
                    pm(cm_.loc[m, ("inferencia_ms_por_registro", "mean")],
                       cm_.loc[m, ("inferencia_ms_por_registro", "std")], 4),
                    f"{cm_.loc[m, ('vazao_registros_por_s', 'mean')]:,.0f}".replace(",", ".")])
        V.add(f"custo.{m}.treino_s", cm_.loc[m, ("treino_s", "mean")], 3)
        V.add(f"custo.{m}.inferencia_ms_por_registro", cm_.loc[m, ("inferencia_ms_por_registro", "mean")], 4)
        V.add(f"custo.{m}.vazao_registros_por_s", cm_.loc[m, ("vazao_registros_por_s", "mean")], 0)
        V.add(f"custo.{m}.selecao_s", cm_.loc[m, ("selecao_s", "mean")], 1)
    (out / "tabelas" / "custo.tex").write_text(tabular("", [
        "Modelo", "Treinamento (s)", "Inferência (ms por registro)", "Vazão (registros/s)"], lin), encoding="utf-8")
    fig_fronteira_custo(resumo_o, cm_, modelos, out / "figuras" / "fronteira_custo.pdf", V)

    # ---------------- testes estatísticos ----------------
    exportar_testes(Ord, pred, modelos, V, out)
    return pred


def exportar_hiperparametros(cfg, R, modelos, V, out):
    linhas_csv, lin = [], []
    for m in modelos:
        if m == "regra_proc":
            lin.append([NOMES_TEX[m], "sem hiperparâmetros (Tabela de cruzamento)", "---"])
            continue
        grade = cfg["grades"][m]
        for r in R[m]:
            linhas_csv.append({"modelo": m, "dobra": r["dobra"], **{k: str(v) for k, v in r["theta"].items()},
                               "kappa_w_interno": max(t["kappa_w_interno"] for t in r["tabela_selecao"])})
        primeiro = True
        for hp, valores in grade.items():
            sel = [_valor_hp(r["theta"][hp]) for r in R[m]]
            moda = pd.Series(sel).value_counts()
            vmoda, cont = moda.index[0], int(moda.iloc[0])
            V.add_txt(f"hiperparametros.{m}.{hp}.moda", vmoda)
            V.add_int(f"hiperparametros.{m}.{hp}.moda_contagem", cont)
            espaco = "; ".join(_valor_hp(v) for v in valores)
            lin.append([NOMES_TEX[m] if primeiro else "", f"{NOMES_HP.get(hp, hp)}: {espaco}",
                        f"{vmoda} ({cont}/{len(R[m])})"])
            primeiro = False
        if m == "elm":
            g = cfg["temperatura"]
            lin.append(["", f"temperatura $T$: {br(g['min'], 2)} a {br(g['max'], 2)} (passo {br(g['passo'], 2)})",
                        "$T^\\star$ por dobra na Tabela~\\ref{tab:calibracao}"])
    pd.DataFrame(linhas_csv).to_csv(out / "csv" / "hiperparametros_por_dobra.csv", index=False)
    (out / "tabelas" / "hiperparametros.tex").write_text(tabular("", [
        "Modelo", "Hiperparâmetro e espaço de busca", "Selecionado (moda entre as dobras)"], lin), encoding="utf-8")


NOMES_HP = {"L": "neurônios ocultos $L$", "ativ": "ativação $g$", "lam": "regularização $\\lambda$",
            "M": "número de modelos $M$", "eps": "\\textit{label smoothing} $\\varepsilon$", "C": "custo $C$",
            "k": "vizinhos $k$", "metrica": "distância", "max_depth": "profundidade máxima",
            "criterio": "critério", "n_estimators": "número de árvores", "max_features": "variáveis por divisão",
            "learning_rate": "taxa de aprendizado", "max_leaf_nodes": "folhas por árvore",
            "max_iter": "iterações", "l2": "regularização L2"}
VALORES_HP = {"relu": "ReLU", "leaky_relu": "\\textit{Leaky} ReLU", "elu": "ELU", "selu": "SELU",
              "swish": "Swish", "euclidean": "euclidiana", "manhattan": "Manhattan", "gini": "Gini",
              "entropy": "entropia", "None": "sem limite", "sqrt": "$\\sqrt{d}$"}


def _valor_hp(v) -> str:
    t = "None" if v is None else str(v)
    if t in VALORES_HP:
        return VALORES_HP[t]
    try:
        x = float(t)
        if x == 0:
            return "0"
        return (f"{x:g}" if abs(x) >= 1e-3 else f"{x:.0e}").replace(".", ",")
    except ValueError:
        return t.replace("_", "\\_")


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    ordem = np.argsort(p)
    adj = np.empty(n)
    acum = 0.0
    for i, j in enumerate(ordem):
        acum = max(acum, min(1.0, (n - i) * p[j]))
        adj[j] = acum
    return adj


def mcnemar(acerto_a: np.ndarray, acerto_b: np.ndarray) -> tuple[float, float, int, int, str]:
    n01 = int(np.sum(~acerto_a & acerto_b))   # só A (ELM) erra
    n10 = int(np.sum(acerto_a & ~acerto_b))   # só B (comparador) erra
    if n01 + n10 == 0:
        return 0.0, 1.0, n01, n10, "sem discordâncias"
    chi2 = (n01 - n10) ** 2 / (n01 + n10)
    if n01 + n10 < 25:
        p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)
        return chi2, p, n01, n10, "exato (binomial)"
    return chi2, float(stats.chi2.sf(chi2, 1)), n01, n10, "qui-quadrado"


def exportar_testes(Ord, pred, modelos, V, out):
    comps = [m for m in modelos if m != "elm"]
    ke = Ord[Ord.modelo == "elm"].sort_values("dobra").kappa_w.to_numpy()
    ae = (pred[pred.modelo == "elm"].sort_values("idx_base").eval("nivel_previsto == nivel_verdadeiro")).to_numpy()
    rows = []
    for c in comps:
        kc = Ord[Ord.modelo == c].sort_values("dobra").kappa_w.to_numpy()
        d = ke - kc
        sd = d.std(ddof=1)
        sw = stats.shapiro(d).pvalue if sd > 0 else float("nan")
        t, pt = (stats.ttest_rel(ke, kc) if sd > 0 else (float("nan"), float("nan")))
        ac = (pred[pred.modelo == c].sort_values("idx_base").eval("nivel_previsto == nivel_verdadeiro")).to_numpy()
        chi2, pm_, n01, n10, tipo = mcnemar(ae, ac)
        rows.append({"comparador": c, "delta_medio_kappa_w": d.mean(), "shapiro_p": sw, "t": t, "p_t": pt,
                     "d_z": d.mean() / sd if sd > 0 else float("nan"), "mcnemar_chi2": chi2,
                     "mcnemar_p": pm_, "n01_so_elm_erra": n01, "n10_so_comparador_erra": n10,
                     "mcnemar_tipo": tipo})
    T = pd.DataFrame(rows)
    T["p_t_holm"] = holm(T.p_t.fillna(1.0).to_numpy())
    T["mcnemar_p_holm"] = holm(T.mcnemar_p.to_numpy())
    T.to_csv(out / "csv" / "testes_estatisticos.csv", index=False)

    def fp(p):
        return "$<$0,001" if p < 0.001 else br(p, 3)
    lin = []
    for _, r in T.iterrows():
        c = r.comparador
        lin.append([f"ELM $\\times$ {NOMES_TEX[c]}", br(r.delta_medio_kappa_w, 4),
                    fp(r.shapiro_p) if np.isfinite(r.shapiro_p) else "---",
                    br(r.t, 2), fp(r.p_t_holm), br(r.d_z, 2), f"{br(r.mcnemar_chi2, 2)} ({fp(r.mcnemar_p_holm)})"])
        for k in ("delta_medio_kappa_w", "shapiro_p", "t", "p_t", "p_t_holm", "d_z", "mcnemar_chi2",
                  "mcnemar_p", "mcnemar_p_holm"):
            V.add(f"testes.{c}.{k}", r[k], 4)
    (out / "tabelas" / "testes_estatisticos.tex").write_text(tabular("lcccccc", [
        "\\textbf{Comparação}", "$\\boldsymbol{\\bar{\\delta}}$ ($\\kappa_w$)", "\\textbf{Shapiro-Wilk ($p$)}",
        "$\\boldsymbol{t}$", "$\\boldsymbol{p_{\\text{Holm}}}$", "$\\boldsymbol{d_z}$",
        "\\textbf{McNemar $\\chi^2$ ($p_{\\text{Holm}}$)}"], lin), encoding="utf-8")


# =============================================================================
def fig_matriz_confusao(cm, caminho):
    plt = _plt()
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{norm[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else "black")
    ax.set_xticks(range(7), ROMANOS)
    ax.set_yticks(range(7), ROMANOS)
    ax.set_xlabel("Nível previsto")
    ax.set_ylabel("Nível verdadeiro")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Proporção da linha")
    fig.savefig(caminho)
    plt.close(fig)


def fig_roc(pred, modelos, caminho, V):
    from sklearn.metrics import roc_auc_score, roc_curve
    plt = _plt()
    fig, (ax, az) = plt.subplots(1, 2, figsize=(7.4, 3.9))
    for i, m in enumerate(modelos):
        q = pred[pred.modelo == m]
        fpr, tpr, _ = roc_curve(q.binario_verdadeiro, q.f_binaria)
        auc = roc_auc_score(q.binario_verdadeiro, q.f_binaria)
        V.add(f"binaria.{m}.roc_auc_agregada", auc)
        ls, mk, cor = ESTILOS[i % len(ESTILOS)]
        rot = f"{NOMES_MODELOS[m]} (AUC = {br(auc, 3)})"
        if m == "regra_proc":  # distribuição degenerada: um único ponto operacional
            yb, pb = q.binario_verdadeiro.to_numpy(), (q.f_binaria.to_numpy() >= 0.5)
            fp_, tp_ = float(np.mean(pb[yb == 0])), float(np.mean(pb[yb == 1]))
            for a in (ax, az):
                a.plot([fp_], [tp_], marker="X", markersize=8, color="0.0", linestyle="none",
                       label=f"Regra PROC (ponto; TFP = {br(fp_, 3)}, TVP = {br(tp_, 3)})")
            continue
        for a in (ax, az):
            a.plot(fpr, tpr, linestyle=ls, marker=mk, markevery=max(1, len(fpr) // 8), markersize=4,
                   color=cor, linewidth=1.2, label=rot)
    ax.plot([0, 1], [0, 1], color="0.7", linewidth=0.8, linestyle=":")
    for a in (ax, az):
        a.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_title("(a) Curva completa", fontsize=9)
    az.set_xlim(-0.002, 0.10)
    az.set_ylim(0.85, 1.002)
    az.set_title("(b) Ampliação do canto superior esquerdo", fontsize=9)
    virgula(ax, az)
    h, rotulos = ax.get_legend_handles_labels()
    fig.legend(h, rotulos, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


def fig_confiabilidade(base, R_elm, caminho, out):
    plt = _plt()
    y = np.concatenate([base.y[r["idx_teste"]] for r in R_elm])
    P0 = np.vstack([r["P_teste_nao_calibrada"] for r in R_elm])
    P1 = np.vstack([r["P_teste"] for r in R_elm])
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle=":", linewidth=0.9, label="Calibração perfeita")
    linhas = []
    for P, rot, ls, mk in ((P0, "Antes ($T = 1$)", "--", "o"), (P1, r"Depois ($T^\star$)", "-", "s")):
        conf = P.max(1)
        ac = (P.argmax(1) + 1) == y
        pts = confiabilidade(conf, ac)
        for p in pts:
            linhas.append({"serie": rot, "bin": p[0], "inf": p[1], "sup": p[2], "conf": p[3], "acc": p[4], "n": p[5]})
        ax.plot([p[3] for p in pts], [p[4] for p in pts], linestyle=ls, marker=mk, color="0.1" if mk == "s" else "0.45",
                markersize=5, linewidth=1.2, label=rot)
    pd.DataFrame(linhas).to_csv(out / "csv" / "diagrama_confiabilidade.csv", index=False)
    ax.set_xlabel("Confiança média no intervalo")
    ax.set_ylabel("Acurácia no intervalo")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    virgula(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(caminho)
    plt.close(fig)


def fig_fronteira_custo(resumo_o, cm_, modelos, caminho, V=None):
    """Fronteira custo x desempenho: x = treino por dobra (log), y = kappa_w médio +- dp;
    regra PROC como linha horizontal; linha ligando os modelos não dominados."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    pts = []
    for i, m in enumerate(modelos):
        if m == "regra_proc":
            continue
        x = float(cm_.loc[m, ("treino_s", "mean")])
        yv = float(resumo_o.loc[m, ("kappa_w", "mean")])
        sd = float(resumo_o.loc[m, ("kappa_w", "std")])
        pts.append((m, x, yv))
        _, mk, _ = ESTILOS[i % len(ESTILOS)]
        ax.errorbar([x], [yv], yerr=[sd], fmt=mk, color="0.1", markersize=6, capsize=2, linewidth=0.9,
                    markerfacecolor="white" if m != "elm" else "0.1", zorder=3)
    ordem_x = sorted(pts, key=lambda p: p[1])
    for j, (m, x, yv) in enumerate(ordem_x):
        ax.annotate(NOMES_MODELOS[m], (x, yv), textcoords="offset points", xytext=(6, 5 if j % 2 == 0 else -12),
                    fontsize=7)
    # não dominados: nenhum outro com treino <= e kappa_w >= (com pelo menos uma desigualdade estrita)
    nd = [p for p in pts if not any((q[1] <= p[1] and q[2] >= p[2]) and (q[1] < p[1] or q[2] > p[2])
                                    for q in pts)]
    nd.sort(key=lambda p: p[1])
    ax.plot([p[1] for p in nd], [p[2] for p in nd], color="0.45", linestyle="--", linewidth=1.0,
            label="Fronteira (não dominados)", zorder=2)
    if "regra_proc" in modelos:
        ax.axhline(float(resumo_o.loc["regra_proc", ("kappa_w", "mean")]), color="0.3", linestyle=":",
                   linewidth=1.1, label="Regra PROC (sem treino)")
    if V is not None:
        V.add_txt("custo.fronteira_nao_dominados", "; ".join(NOMES_MODELOS[p[0]] for p in nd))
    ax.set_xscale("log")
    ax.set_xlabel("Tempo de treinamento por dobra (s, escala logarítmica)")
    ax.set_ylabel("$\\kappa_w$ quadrático (média $\\pm$ dp nas dobras)")
    virgula(ax)
    ax.margins(x=0.3)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.savefig(caminho)
    plt.close(fig)


# =============================================================================
def exportar_cefc(cfg, base, R, V: Valores, out: Path, rc, pred: pd.DataFrame) -> str:
    from protea_m.cefc.analise import ROTULOS_FALHA
    from protea_m.cefc.blocos import NOMES_EXPLICADORES
    B = int(cfg["cefc"].get("bootstrap", {}).get("B", 2000))
    sem = int(cfg["semente"])
    alpha = rc.alpha
    cb = rc.certificacao_por_bloco()
    cb.to_csv(out / "csv" / "cefc_certificacao_por_bloco.csv", index=False)
    # coerência: UVEFR = C * R_acc e contagens
    for _, r in cb.iterrows():
        if r.cobertura > 0:
            assert np.isclose(r.uvefr, r.cobertura * r.risco_aceito), "UVEFR != C*R_acc"
        assert np.isclose(r.uvefr, r.uvefr_resumo) and np.isclose(r.cobertura, r.cobertura_resumo)
        if not r.certificado:
            assert r.cobertura == 0, "bloco não certificado liberou explicações"
    tab = rc.por_explicador(B, sem)
    tab.to_csv(out / "csv" / "cefc_resultados.csv", index=False)
    escolhido, regra = rc.escolher_explicador(tab)
    (out / "cefc_explicador_adotado.json").write_text(json.dumps(
        {"explicador": escolhido, "regra": regra}, ensure_ascii=False, indent=1), encoding="utf-8")
    V.add_txt("cefc.explicador_adotado", NOMES_EXPLICADORES[escolhido])
    n_dob = len(rc.dobras)
    lin = []
    for _, r in tab.iterrows():
        lin.append([r.nome, f"{int(r.dobras_certificadas)}/{n_dob}", br(r.cobertura), br(r.uvefr),
                    br(r.risco_aceito), br(r.aurc_e)])
        e = r.explicador
        for c in ("m_gate", "n", "k", "t_estrela", "U", "cobertura", "uvefr", "risco_aceito",
                  "risco_aceito_agregado", "aurc_e", "prevalencia_erro", "uvefr_ic_inf", "uvefr_ic_sup",
                  "cobertura_ic_inf", "cobertura_ic_sup"):
            V.add(f"cefc.{e}.{c}", r[c], 3)
        V.add_int(f"cefc.{e}.dobras_certificadas", r.dobras_certificadas)
        V.add_int(f"cefc.{e}.N_e_total", r.N_e_total)
    (out / "tabelas" / "resultados_cefc.tex").write_text(tabular("", [
        "Explicador", "Blocos certificados", "Cobertura", "UVEFR", "Risco aceito", "AURC-E"], lin),
        encoding="utf-8")
    V.add("cefc.uvefr_min", tab.uvefr.min())
    V.add("cefc.uvefr_max", tab.uvefr.max())
    V.add("cefc.cobertura_min", tab.cobertura.min())
    V.add("cefc.cobertura_max", tab.cobertura.max())
    V.add_int("cefc.explicadores_uvefr_abaixo_alpha", int((tab.uvefr <= alpha).sum()))
    V.add_int("cefc.explicadores_risco_aceito_abaixo_alpha", int((tab.risco_aceito_agregado <= alpha).sum()))

    # certificação por bloco (tabela)
    lin, meio, ant = [], [], None
    for _, r in cb.iterrows():
        if ant is not None and r.explicador != ant:
            meio.append(len(lin))
        ant = r.explicador
        lin.append([NOMES_EXPLICADORES[r.explicador], str(int(r.dobra)), str(int(r.m_gate)), str(int(r.n)),
                    str(int(r.k)), br(r.t_estrela, 3) if r.t_estrela >= 0 else "---", br(r.U, 3),
                    "sim" if r.certificado else "não"])
    (out / "tabelas" / "cefc_blocos.tex").write_text(tabular("", [
        "Explicador", "Dobra", "m_gate", "n", "k", "t*", "U_{1-delta}", "Certificado"], lin, meio=meio),
        encoding="utf-8")

    # por falha (explicador adotado) + CSV para todos
    todas = []
    for e in rc.explicadores:
        pf = rc.por_falha(e)
        pf.insert(0, "explicador", e)
        todas.append(pf)
    pd.concat(todas).to_csv(out / "csv" / "cefc_por_falha.csv", index=False)
    pf = rc.por_falha(escolhido)
    lin = []
    nf = pf[pf.falha == "none"].iloc[0]
    lin.append(["Sem falha", f"\\multicolumn{{6}}{{c}}{{cobertura {br(nf.cobertura)}; UVEFR {br(nf.uvefr)}}}"])
    V.add("cefc.adotado.sem_falha.cobertura", nf.cobertura)
    V.add("cefc.adotado.sem_falha.uvefr", nf.uvefr)
    for f in ["insufficient_sampling", "background_corruption", "invalid_neighborhood",
              "surrogate_misspecification", "input_noise"]:
        cel = []
        for lv in cfg["cefc"].get("severidades", [0.1, 0.2, 0.35]):
            q = pf[(pf.falha == f) & np.isclose(pf.severidade, lv)]
            if len(q):
                cel += [br(q.iloc[0].cobertura), br(q.iloc[0].uvefr)]
                V.add(f"cefc.adotado.{f}.{lv}.cobertura", q.iloc[0].cobertura)
                V.add(f"cefc.adotado.{f}.{lv}.uvefr", q.iloc[0].uvefr)
            else:
                cel += ["---", "---"]
        lin.append([ROTULOS_FALHA[f]] + cel)
    (out / "tabelas" / "cefc_por_falha.tex").write_text(tabular("", [
        "Falha", "Cob. 0,10", "UVEFR 0,10", "Cob. 0,20", "UVEFR 0,20", "Cob. 0,35", "UVEFR 0,35"], lin),
        encoding="utf-8")

    # curva risco x cobertura
    curvas = pd.concat([rc.curva_risco_cobertura(e, min(B, 1000), sem) for e in rc.explicadores])
    curvas.to_csv(out / "csv" / "cefc_risco_cobertura.csv", index=False)
    fig_risco_cobertura(curvas, tab, alpha, out / "figuras" / "risco_cobertura.pdf")

    # sensibilidade
    sens_all = []
    for e in rc.explicadores:
        s = rc.sensibilidade(e)
        s.insert(0, "explicador", e)
        sens_all.append(s)
    pd.concat(sens_all).to_csv(out / "csv" / "cefc_sensibilidade.csv", index=False)
    s = rc.sensibilidade(escolhido)
    lin = []
    for _, r in s.iterrows():
        lin.append([r.rotulo, br(r.prevalencia_erro), "---" if r.estudo == "full" else br(r.concordancia),
                    br(r.cobertura), br(r.uvefr), br(r.aurc_e)])
        for c in ("prevalencia_erro", "concordancia", "cobertura", "uvefr", "aurc_e"):
            V.add(f"cefc.sensibilidade.{r.estudo}.{c}", r[c])
    (out / "tabelas" / "cefc_sensibilidade.tex").write_text(tabular("lccccc", [
        "\\textbf{Variante}", "\\textbf{Prevalência de erro}", "\\textbf{Concordância}", "\\textbf{Cobertura}",
        "\\textbf{UVEFR}", "\\textbf{AURC-E}"], lin), encoding="utf-8")
    full_auc = s[s.estudo == "full"].aurc_e.iloc[0]
    V.add("cefc.sensibilidade.delta_aurc_sem_zstab",
          s[s.estudo == "study_detector_no_stability"].aurc_e.iloc[0] - full_auc)
    Rr = rc.R[(rc.R.explicador == escolhido) & (rc.R.fault == "background_corruption")]
    if len(Rr):
        V.add("cefc.referencia_limpa.taxa_erro_R0", Rr.clean_reference_failure.astype(float).mean())
        V.add("cefc.referencia_limpa.taxa_erro_corrompida", Rr.failure.astype(float).mean())
    allr = rc.R[rc.R.fault == "background_corruption"]
    if len(allr):  # agregado sobre os explicadores baseados em referência (únicos sujeitos a essa falha)
        V.add("cefc.referencia_limpa.aplicaveis.taxa_erro_R0", allr.clean_reference_failure.astype(float).mean())
        V.add("cefc.referencia_limpa.aplicaveis.taxa_erro_corrompida", allr.failure.astype(float).mean())
    for e, g in allr.groupby("explicador"):
        V.add(f"cefc.referencia_limpa.{e}.taxa_erro_R0", g.clean_reference_failure.astype(float).mean())
        V.add(f"cefc.referencia_limpa.{e}.taxa_erro_corrompida", g.failure.astype(float).mean())

    # comparadores
    comp_all = []
    for e in rc.explicadores:
        c = rc.comparadores(e, B, sem)
        c.insert(0, "explicador", e)
        comp_all.append(c)
    pd.concat(comp_all).to_csv(out / "csv" / "cefc_comparadores.csv", index=False)
    c = rc.comparadores(escolhido, B, sem)
    lin = []
    for _, r in c.iterrows():
        sem_cert = r.dobras_certificadas is None or pd.isna(r.dobras_certificadas)
        dc = "---" if sem_cert else f"{int(r.dobras_certificadas)}/{n_dob}"
        lin.append([r.rotulo, dc, br(r.cobertura), br(r.uvefr), br(r.risco_aceito), br(r.aurc_e)])
        for k in ("cobertura", "uvefr", "risco_aceito", "aurc_e", "dif_uvefr_ponto_operacao", "dif_ic_inf",
                  "dif_ic_sup", "dif_uvefr_cobertura_pareada", "dif_par_ic_inf", "dif_par_ic_sup"):
            if k in r and pd.notna(r[k]):
                V.add(f"cefc.comparadores.{r.metodo}.{k}", r[k], 4)
    (out / "tabelas" / "cefc_comparadores.tex").write_text(tabular("lccccc", [
        "\\textbf{Mecanismo}", "\\textbf{Dobras certificadas}", "\\textbf{Cobertura}", "\\textbf{UVEFR}",
        "\\textbf{Risco aceito}", "\\textbf{AURC-E}"], lin, meio=[12]), encoding="utf-8")
    dec = rc.decomposicao([escolhido])
    for k, v in dec.items():
        V.add(f"cefc.decomposicao.adotado.{k}", v, 4)
    for k, v in rc.decomposicao().items():
        V.add(f"cefc.decomposicao.todos.{k}", v, 4)
    pd.DataFrame([{"escopo": "adotado", **dec}, {"escopo": "todos", **rc.decomposicao()}]).to_csv(
        out / "csv" / "cefc_decomposicao_uvefr.csv", index=False)

    # robustez fora do certificado
    rob = rc.robustez()
    rob.to_csv(out / "csv" / "cefc_robustez.csv", index=False)
    rr = rob[rob.explicador == escolhido]
    lin = []
    for _, r in rr.iterrows():
        rot = "Sem falha" if r.falha == "none" else ("Ruído gaussiano" if r.falha == "input_noise" else "Ruído $t_3$")
        lin.append([rot, br(r.severidade, 3), str(int(r.N)), br(r.prevalencia_erro), br(r.cobertura), br(r.uvefr),
                    br(r.risco_aceito)])
        V.add(f"cefc.robustez.{r.falha}.{r.severidade}.uvefr", r.uvefr)
        V.add(f"cefc.robustez.{r.falha}.{r.severidade}.cobertura", r.cobertura)
    (out / "tabelas" / "cefc_robustez.tex").write_text(tabular("lcccccc", [
        "\\textbf{Condição}", "\\textbf{Severidade}", "$\\boldsymbol{N}$", "\\textbf{Prevalência de erro}",
        "\\textbf{Cobertura}", "\\textbf{UVEFR}", "\\textbf{Risco aceito}"], lin), encoding="utf-8")

    # custo do CEFC
    cu = rc.custo()
    cu.to_csv(out / "csv" / "cefc_custo.csv", index=False)
    lin = []
    for _, r in cu.iterrows():
        lin.append([r.nome, br(r.consultas_por_explicacao_explicador, 0), br(r.consultas_por_explicacao_operacional, 0),
                    br(r.segundos_por_explicacao, 4), br(r.segundos_por_explicacao_liberada, 3),
                    br(r.segundos_bloco_medio / 60, 1)])
        for k in ("consultas_por_explicacao_explicador", "consultas_por_explicacao_operacional",
                  "segundos_por_explicacao", "segundos_por_explicacao_liberada", "segundos_bloco_medio"):
            V.add(f"cefc.custo.{r.explicador}.{k}", r[k], 4)
    (out / "tabelas" / "cefc_custo.tex").write_text(tabular("lccccc", [
        "\\textbf{Explicador}", "\\textbf{Consultas (explicador)}", "\\textbf{Consultas (expl. + sinais)}",
        "\\textbf{s por explicação}", "\\textbf{s por expl. liberada}", "\\textbf{min por bloco}"], lin),
        encoding="utf-8")
    tot_blocos = sum(b["segundos"] for b in rc.blocos)
    V.add("cefc.custo.segundos_por_dobra_todos_explicadores", tot_blocos / max(1, n_dob), 1)

    # decisões por registro e erro por decisão
    pe = pred[pred.modelo == "elm"].set_index("idx_base")
    linhas = []
    for e in rc.explicadores:
        d = rc.decisao_registros(e)
        assert len(d) == 700 * n_dob or cfg["cefc"].get("max_instancias_teste")
        pred.loc[pred.modelo == "elm", f"decisao_{e}"] = pred.loc[pred.modelo == "elm", "idx_base"].map(
            dict(zip(d.idx_base, np.where(d.aceito, "EXPLICAR", "ABSTER"))))
        q = pe.loc[d.idx_base]
        for dec, mask in (("EXPLICAR", d.aceito.to_numpy()), ("ABSTER", ~d.aceito.to_numpy())):
            qq = q[mask]
            if len(qq) == 0:
                linhas.append({"explicador": e, "decisao": dec, "n": 0})
                continue
            err = np.abs(qq.nivel_previsto - qq.nivel_verdadeiro)
            linhas.append({"explicador": e, "decisao": dec, "n": len(qq), "proporcao": len(qq) / len(q),
                           "acuracia_nivel": float((err == 0).mean()), "mae": float(err.mean()),
                           "acerto_pm1": float((err <= 1).mean()),
                           "acuracia_binaria": float((qq.pred_binaria == qq.binario_verdadeiro).mean())})
        # abstenção por nível verdadeiro e por |f - 0,5|
    Ed = pd.DataFrame(linhas)
    Ed.to_csv(out / "csv" / "erro_por_decisao.csv", index=False)
    lin = []
    for e in rc.explicadores:
        cel = [NOMES_EXPLICADORES[e]]
        for dec in ("EXPLICAR", "ABSTER"):
            r = Ed[(Ed.explicador == e) & (Ed.decisao == dec)].iloc[0]
            cel += [str(int(r.n)), br(r.get("acuracia_nivel", np.nan)), br(r.get("mae", np.nan)),
                    br(r.get("acerto_pm1", np.nan))]
            for k in ("n", "proporcao", "acuracia_nivel", "mae", "acerto_pm1", "acuracia_binaria"):
                if k in r and pd.notna(r[k]):
                    V.add(f"erro_por_decisao.{e}.{dec}.{k}", r[k], 0 if k == "n" else 3)
        lin.append(cel)
        # IC 95% bootstrap (registros, estratificado por dobra) da diferença EXPLICAR - ABSTER
        d = rc.decisao_registros(e)
        q = pe.loc[d.idx_base]
        ok = (q.nivel_previsto.to_numpy() == q.nivel_verdadeiro.to_numpy()).astype(float)
        err = np.abs(q.nivel_previsto.to_numpy() - q.nivel_verdadeiro.to_numpy()).astype(float)
        A = d.aceito.to_numpy()
        if A.any() and (~A).any():
            rng = np.random.default_rng(int(cfg["semente"]))
            dob = d.dobra.to_numpy()
            difs_acc, difs_mae = [], []
            for _ in range(B):
                idx = np.concatenate([rng.choice(np.flatnonzero(dob == k), (dob == k).sum()) for k in np.unique(dob)])
                a, o, m_ = A[idx], ok[idx], err[idx]
                if a.any() and (~a).any():
                    difs_acc.append(o[a].mean() - o[~a].mean())
                    difs_mae.append(m_[a].mean() - m_[~a].mean())
            V.add(f"erro_por_decisao.{e}.dif_acuracia", ok[A].mean() - ok[~A].mean())
            V.add(f"erro_por_decisao.{e}.dif_acuracia_ic_inf", np.percentile(difs_acc, 2.5))
            V.add(f"erro_por_decisao.{e}.dif_acuracia_ic_sup", np.percentile(difs_acc, 97.5))
            V.add(f"erro_por_decisao.{e}.dif_mae", err[A].mean() - err[~A].mean())
            V.add(f"erro_por_decisao.{e}.dif_mae_ic_inf", np.percentile(difs_mae, 2.5))
            V.add(f"erro_por_decisao.{e}.dif_mae_ic_sup", np.percentile(difs_mae, 97.5))
    (out / "tabelas" / "erro_por_decisao.tex").write_text(tabular("", [
        "Explicador", "n", "Acurácia", "MAE", "+-1 (EXPLICAR)", "n", "Acurácia", "MAE", "+-1 (ABSTER)"], lin),
        encoding="utf-8")
    d = rc.decisao_registros(escolhido)
    q = pe.loc[d.idx_base].copy()
    q["aceito"] = d.aceito.to_numpy()
    V.add("cefc.adotado.pct_explicar_teste", q.aceito.mean(), 1, pct=True)
    ab = q.groupby("nivel_verdadeiro").aceito.apply(lambda s: 1 - s.mean())
    q["faixa_f"] = pd.cut((q.f_binaria - 0.5).abs(), [0, 0.1, 0.2, 0.3, 0.4, 0.5 + 1e-9], include_lowest=True)
    ab2 = q.groupby("faixa_f", observed=False).aceito.apply(lambda s: 1 - s.mean() if len(s) else np.nan)
    pd.DataFrame({"nivel_verdadeiro": ab.index, "taxa_abstencao": ab.values}).to_csv(
        out / "csv" / "abstencao_por_nivel.csv", index=False)
    pd.DataFrame({"faixa_abs_f_menos_0_5": ab2.index.astype(str), "taxa_abstencao": ab2.values,
                  "n": q.groupby("faixa_f", observed=False).size().values}).to_csv(
        out / "csv" / "abstencao_por_faixa_f.csv", index=False)
    for nv, v in ab.items():
        V.add(f"cefc.adotado.abstencao_nivel.{ROMANOS[int(nv) - 1]}", v)
    return escolhido


def fig_risco_cobertura(curvas, tab, alpha, caminho):
    from protea_m.cefc.blocos import NOMES_EXPLICADORES
    plt = _plt()
    es = list(dict.fromkeys(curvas.explicador))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    for ax, e in zip(axs.ravel(), es):
        c = curvas[curvas.explicador == e]
        ax.fill_between(c.cobertura, c.ic_inf, c.ic_sup, color="0.8", linewidth=0, label="IC 95% (bootstrap)")
        ax.plot(c.cobertura, c.risco, color="0.05", linewidth=1.3, label="Risco empírico")
        ax.axhline(alpha, color="0.35", linestyle="--", linewidth=0.9, label="$\\alpha$ = 0,15")
        t = tab[tab.explicador == e].iloc[0]
        if t.cobertura > 0:
            ax.plot([t.cobertura], [t.risco_aceito_agregado], marker="D", color="0.0", markersize=6,
                    markerfacecolor="white", linestyle="none", label="Ponto de operação ($t^\\star$)")
        ax.set_title(NOMES_EXPLICADORES[e], fontsize=9)
        ax.set_xlim(0, 1)
        virgula(ax)
    for ax in axs[-1]:
        ax.set_xlabel("Cobertura")
    for ax in axs[:, 0]:
        ax.set_ylabel("Risco entre as liberadas")
    h, rotulos = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(h, rotulos, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


# =============================================================================
def _versao(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def escrever_manifesto(cfg, out: Path, comando: str, escolhido):
    import dependable_xai
    try:
        commit = subprocess.run(["git", "-C", str(RAIZ_REPO), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=False).stdout.strip() or None
    except OSError:
        commit = None
    gpu = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        gpu = None
    tempos = {}
    for sub in ("preditivo", "cefc"):
        d = out / "checkpoints" / sub
        s = 0.0
        for f in d.glob("*.pkl") if d.exists() else []:
            r = ler_pickle(f)
            s += sum(float(r.get(c, 0.0)) for c in ("segundos", "tempo_selecao_s", "tempo_treino_s"))
        tempos[sub + "_soma_segundos"] = s
    op = out / "modelo_operacao" / "modelo.json"
    arquivos = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and "checkpoints" not in f.parts and "logs" not in f.parts and f.name != "manifesto.json":
            arquivos[str(f.relative_to(out)).replace("\\", "/")] = hashlib.sha256(f.read_bytes()).hexdigest()
    man = {
        "gerado_em": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "comando": comando,
        "config": publico(cfg["_arquivo"]), "config_sha256": sha256_arquivo(Path(cfg["_arquivo"])),
        "perfil": cfg.get("perfil"), "semente": cfg["semente"],
        "codigo_commit": commit,
        "dados": {"arquivo": publico(caminho_dados(cfg)), "sha256": sha256_arquivo(caminho_dados(cfg)),
                  "versao": "MARSOCH v2.2.1"},
        "bibliotecas": {p: _versao(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib",
                                                 "lime", "shap", "torch", "joblib", "threadpoolctl")},
        "dependable_xai": {"versao": dependable_xai.__version__, "caminho": publico(dependable_xai.__file__)},
        "python": sys.version, "plataforma": platform.platform(), "processador": platform.processor(),
        "gpu": gpu, "backend_cefc": cfg.get("cefc", {}).get("backend"),
        "explicador_adotado": escolhido,
        "modelo_operacao": json.loads(op.read_text(encoding="utf-8"))["versao"] if op.exists() else None,
        "tempos": tempos,
        "arquivos_sha256": arquivos,
    }
    (out / "manifesto.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
