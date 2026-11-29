"""Análises da validação clínica: Etapas 1a, 1b, 1c, 1d, 2 e validade social (contrato v2).

Entrada: uma pasta com os formulários preenchidos (nomes dos modelos em ``modelos/``) e
``predicoes_protea.csv`` (``python -m protea_m prever``). Saída: ``valores.json``, ``tabelas/*.tex``
(corpos das tabelas, no layout de Resultados.tex) e ``figuras/*.pdf``.

Uso: ``python -m protea_m clinico analisar --dados <pasta> --saida <pasta>``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import estatistica as st
from .formularios import AFIRMACOES_VS, CRITERIOS_FIDELIDADE, ITENS_IVC, PASSOS
from .saida import MARCA_FICTICIO, Saida, fmt, fmt_ic, fmt_miq, fmt_p

ROMANO = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII"}
AJUDA = {"I": 0, "V": 1, "G": 2, "M": 3, "F": 4, "N": 4}   # grau de ajuda a_{k,s}
CATEGORIAS_CORRECAO = ["formato", "texto", "imagem", "passos", "restricoes"]
MIN_SESSOES_A, MIN_SESSOES_B = 6, 5  # WWC 5.0 (padrões sem ressalvas)


def _ler(pasta: Path, nome: str) -> pd.DataFrame | None:
    p = pasta / nome
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"codigo_crianca": str, "especialista": str, "participante": str, "explicacao": str})
    return df if len(df) else None


def _niveis(pasta: Path) -> pd.DataFrame | None:
    """Uma linha por criança: predição, nível de referência, do especialista de entrada e da regra PROC."""
    col, sor, pred = (_ler(pasta, n) for n in ("coleta_etapa1a.csv", "sorteio_etapa1a.csv", "predicoes_protea.csv"))
    if col is None or sor is None or pred is None:
        return None
    from .preparo import nivel_regra_proc
    idx = col.set_index(["codigo_crianca", "especialista"])
    d = sor.merge(pred, on="codigo_crianca")
    d["y_ref"] = [int(idx.loc[(c, e), "nivel_atribuido"]) for c, e in zip(d.codigo_crianca, d.especialista_referencia)]
    d["y_ent"] = [int(idx.loc[(c, e), "nivel_atribuido"]) for c, e in zip(d.codigo_crianca, d.especialista_entrada)]
    d["y_proc"] = [nivel_regra_proc(idx.loc[(c, e)].to_dict()) for c, e in zip(d.codigo_crianca, d.especialista_entrada)]
    return d


# ------------------------------------------------------------------------------ Etapa 1a
METRICAS_1A = [("kappa", r"\textit{Kappa} ponderado quadrático", st.kappa_ponderado, 2, False),
               ("mae", "Erro absoluto médio (níveis)", st.mae, 2, False),
               ("acerto1", r"Acerto em até um nível (\%)", st.acerto_1, 1, True),
               ("acuracia", r"Acurácia (\%)", st.acuracia, 1, True),
               ("acuracia_bin", r"Acurácia binária (\%)", st.acuracia_binaria, 1, True)]


def etapa1a(pasta: Path, out: Saida) -> dict:
    d = _niveis(pasta)
    if d is None:
        return {"executada": False}
    yref = d.y_ref.to_numpy(int)
    comps = {"sistema": d.nivel_previsto.to_numpy(int), "proc": d.y_proc.to_numpy(int), "especialistas": d.y_ent.to_numpy(int)}
    res, linhas = {"n": int(len(d))}, []
    for chave, rot, f, casas, pct in METRICAS_1A:
        lin = [rot]
        for nome, y in comps.items():
            e = st.bootstrap_ic(f, yref, y)
            res.setdefault(chave, {})[nome] = e
            out.valor(f"etapa1a_{chave}_{nome}", e[0], casas, pct, fmt_ic(*e, casas, pct))
            lin.append(fmt_ic(*e, casas, pct))
        linhas.append(lin)
    dk = st.bootstrap_diferenca(st.kappa_ponderado, yref, comps["sistema"], comps["proc"])
    res["diferenca_kappa_proc"] = dk
    out.valor("etapa1a_diferenca_kappa_proc", dk[0], 2, texto=fmt_ic(*dk))
    linhas.append([r"Diferença de $\kappa_w$ em relação ao \textsc{PROTEA-M}", "---", fmt_ic(*dk), "---"])
    h1 = st.regra_h1(res["kappa"]["sistema"][1], res["kappa"]["sistema"][2])
    res["h1"] = h1
    out.valor("etapa1a_h1", None, texto=h1)
    # calibração nos dados reais
    P = d[[f"p{k}" for k in range(1, 8)]].to_numpy(float)
    ybin = st.binario(yref)
    cal = {"brier_7": st.brier_multiclasse(P, yref), "ece_7": st.ece_topo(P, yref),
           "brier_bin": st.brier_binario(d.f_binaria, ybin), "ece_bin": st.ece_binario(d.f_binaria, ybin)}
    res["calibracao"] = cal
    rot_cal = [("brier_7", r"\textit{Brier score} (tarefa ordinal)"), ("ece_7", "ECE (tarefa ordinal)"),
               ("brier_bin", r"\textit{Brier score} (tarefa binária)"), ("ece_bin", "ECE (tarefa binária)")]
    linhas.append([r"\midrule"])
    for k, rot in rot_cal:
        out.valor(f"etapa1a_{k}", cal[k], 3)
        linhas.append([rot, fmt(cal[k], 3), "---", "---"])
    out.tabela("tab_etapa1a", linhas)
    # consenso (análise complementar)
    cons = _ler(pasta, "consenso_etapa1a.csv")
    if cons is not None:
        dc = d.merge(cons, on="codigo_crianca")
        res["consenso"] = {}
        for k, _r, f, casas, pct in METRICAS_1A:
            e = st.bootstrap_ic(f, dc.nivel_consenso.to_numpy(int), dc.nivel_previsto.to_numpy(int))
            res["consenso"][k] = e
            out.valor(f"etapa1a_{k}_consenso", e[0], casas, pct, fmt_ic(*e, casas, pct))
    M = st.matriz_confusao(yref, comps["sistema"])
    res["matriz_confusao"] = M.tolist()
    _figura_confusao(M, out.caminho_figura("confusao_clinica.pdf"))
    acerto_topo = (P.argmax(1) + 1 == yref).astype(float)
    pf = np.asarray(d.f_binaria, float)
    conf_bin = np.where(pf >= 0.5, pf, 1 - pf)
    acerto_bin = ((pf >= 0.5).astype(int) == ybin).astype(float)
    res["confiabilidade"] = {"ordinal": st.curva_confiabilidade(P.max(1), acerto_topo),
                             "binaria": st.curva_confiabilidade(conf_bin, acerto_bin)}
    _figura_confiabilidade(res["confiabilidade"], out.caminho_figura("confiabilidade_clinica.pdf"))
    res["tempo"] = _tempo(pasta, out)
    return res


def _tempo(pasta: Path, out: Saida) -> dict:
    t = _ler(pasta, "tempos_etapa1a.csv")
    if t is None:
        return {"executada": False}
    w = st.wilcoxon_pareado(t.tempo_manual_min, t.tempo_assistido_min)
    man, ass = st.mediana_iiq(t.tempo_manual_min), st.mediana_iiq(t.tempo_assistido_min)
    cols = [f"correcoes_{c}" for c in CATEGORIAS_CORRECAO]
    total = t[cols].fillna(0).sum(1)
    cor = st.mediana_iiq(total)
    sem = float(np.mean(total == 0))
    por_cat = {c: int(t[f"correcoes_{c}"].fillna(0).sum()) for c in CATEGORIAS_CORRECAO}
    res = {"manual": man, "assistido": ass, "wilcoxon": w, "correcoes": cor, "sem_correcao": sem, "por_categoria": por_cat}
    out.valor("etapa1a_tempo_manual", man[0], 1, texto=fmt_miq(*man))
    out.valor("etapa1a_tempo_assistido", ass[0], 1, texto=fmt_miq(*ass))
    out.valor("etapa1a_tempo_diferenca", w["mediana_diferenca"], 1,
              texto=fmt_miq(w["mediana_diferenca"], *w["iiq_diferenca"]))
    out.valor("etapa1a_tempo_diferenca_ic", w["mediana_diferenca"], 1, texto=fmt_ic(w["mediana_diferenca"], *w["ic95"], 1))
    out.valor("etapa1a_tempo_p", w["p"], 3)
    out.valor("etapa1a_correcoes", cor[0], 1, texto=fmt_miq(*cor))
    out.valor("etapa1a_sem_correcao", sem, 1, True)
    out.tabela("tab_etapa1a_tempo", [
        ["Tempo no fluxo manual (min, mediana [IIQ])", fmt_miq(*man)],
        ["Tempo no fluxo assistido (min, mediana [IIQ])", fmt_miq(*ass)],
        ["Diferença pareada, manual menos assistido (min, mediana [IIQ])",
         fmt_miq(w["mediana_diferenca"], *w["iiq_diferenca"])],
        [r"Teste dos postos sinalizados de Wilcoxon ($p$)", fmt_p(w["p"])],
        ["Correções por história (mediana [IIQ])", fmt_miq(*cor)],
        [r"Histórias usadas sem correção (\%)", fmt(sem, 1, True)],
        ["Correções por categoria: formato; texto; imagem; passos; restrições sensoriais (n)",
         "; ".join(str(por_cat[c]) for c in CATEGORIAS_CORRECAO)],
    ])
    return res


def _figura_confusao(M: np.ndarray, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(M, cmap="Greys")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks(range(7), [ROMANO[k] for k in range(1, 8)])
    ax.set_yticks(range(7), [ROMANO[k] for k in range(1, 8)])
    ax.set_xlabel("Nível previsto pelo PROTEA-M")
    ax.set_ylabel("Nível de referência (especialista)")
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def _figura_confiabilidade(curvas: dict, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, (nome, titulo) in zip(axs, (("ordinal", "Tarefa ordinal (nível previsto)"), ("binaria", "Tarefa binária"))):
        c = curvas[nome]
        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
        ax.plot([b["conf"] for b in c], [b["freq"] for b in c], marker="o", color="black")
        for b in c:
            ax.annotate(str(b["n"]), (b["conf"], b["freq"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confiança média")
        ax.set_ylabel("Frequência de acerto")
        ax.set_title(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ------------------------------------------------------------------------------ participantes
def participantes(pasta: Path, out: Saida) -> dict:
    col, sor, esp, ordem = (_ler(pasta, n) for n in ("coleta_etapa1a.csv", "sorteio_etapa1a.csv",
                                                       "especialistas.csv", "ordem_etapa2.csv"))
    if col is None or sor is None:
        return {}
    ref = sor.merge(col, left_on=["codigo_crianca", "especialista_referencia"], right_on=["codigo_crianca", "especialista"])
    grupos = {"etapa1": ref}
    if ordem is not None:
        grupos["etapa2"] = ref[ref.codigo_crianca.isin(set(ordem.codigo_crianca))]
    res = {}
    for g, df in grupos.items():
        res[g] = {"n": int(len(df)),
                  "idade": (float(df.idade_meses.mean()), float(df.idade_meses.std(ddof=1)) if len(df) > 1 else float("nan")),
                  "masculino": int((df.sexo_f == 0).sum()),
                  "niveis": {int(k): int(v) for k, v in df.nivel_atribuido.value_counts().sort_index().items()},
                  "hiper_auditiva": int((df.reat_auditiva == 2).sum())}

    def cel(g, campo):
        if g not in res:
            return "---"
        r = res[g]
        if campo == "idade":
            return f"{fmt(r['idade'][0], 1)} $\\pm$ {fmt(r['idade'][1], 1)}"
        if campo == "niveis":
            return "; ".join(f"{ROMANO[k]}: {v}" for k, v in r["niveis"].items()) or "---"
        return str(r[campo])
    linhas = [["Crianças (n)", cel("etapa1", "n"), cel("etapa2", "n")],
              [r"Idade em meses (média $\pm$ DP)", cel("etapa1", "idade"), cel("etapa2", "idade")],
              ["Sexo masculino (n)", cel("etapa1", "masculino"), cel("etapa2", "masculino")],
              ["Nível da Matriz atribuído pelos especialistas (I a VII)", cel("etapa1", "niveis"), cel("etapa2", "niveis")],
              ["Crianças com hiper-reatividade auditiva (n)", cel("etapa1", "hiper_auditiva"), cel("etapa2", "hiper_auditiva")]]
    if esp is not None:
        a = esp.anos_experiencia.astype(float)
        linhas.append([r"Especialistas (n; anos de experiência, média $\pm$ DP)",
                       f"{len(esp)}; {fmt(a.mean(), 1)} $\\pm$ {fmt(a.std(ddof=1), 1)}", "---"])
        n1d = int(esp.etapa1d.fillna(0).astype(int).sum()) if "etapa1d" in esp else 0
        linhas.append(["Especialistas na Etapa 1d (n)", str(n1d), "---"])
        res["especialistas"] = {"n": int(len(esp)), "anos": (float(a.mean()), float(a.std(ddof=1))), "etapa1d": n1d}
    out.tabela("tab_participantes", linhas)
    return res


# ------------------------------------------------------------------------------ Etapa 1b
def etapa1b(pasta: Path, out: Saida) -> dict:
    av, chave, pred = (_ler(pasta, n) for n in ("avaliacao_etapa1b.csv", "chave_explicacoes_etapa1b.csv",
                                                  "predicoes_protea.csv"))
    if av is None or pred is None:
        return {"executada": False}
    res, linhas = {}, []
    n, n_exp = len(pred), int((pred.decisao_cefc == "EXPLICAR").sum())
    res["explicar"] = (n_exp, n_exp / n if n else float("nan"))
    out.valor("etapa1b_n_explicar", n_exp, texto=f"{n_exp} ({fmt(res['explicar'][1], 1, True)}\\%)")
    linhas.append([r"Crianças com decisão \textsc{Explicar} (n, \%)", f"{n_exp} ({fmt(res['explicar'][1], 1, True)}\\%)"])
    a = av.merge(pred[["codigo_crianca", "decisao_cefc"]], on="codigo_crianca")
    exp = a[a.decisao_cefc == "EXPLICAR"]
    if chave is not None:
        exp = exp.merge(chave[["codigo_crianca", "explicacao", "origem"]], on=["codigo_crianca", "explicacao"])
    else:
        exp = exp.assign(origem=np.nan)
    # nota de cada explicação = média dos especialistas; diferença pareada por criança
    media = exp.groupby(["codigo_crianca", "origem"])[["justificam", "compreensivel"]].mean().reset_index()
    piv = media.pivot(index="codigo_crianca", columns="origem", values="justificam")
    lib = piv["liberada"] if "liberada" in piv else pd.Series(dtype=float)
    ctl = piv["controle"] if "controle" in piv else pd.Series(dtype=float)
    par = pd.concat([lib, ctl], axis=1, keys=["l", "c"]).dropna()
    w = st.wilcoxon_pareado(par.l, par.c, alternativa="greater") if len(par) else {
        "mediana_diferenca": float("nan"), "iiq_diferenca": [float("nan")] * 2, "p": float("nan")}
    h2 = "aceita" if (w["mediana_diferenca"] > 0 and w["p"] < 0.05) else "não aceita"
    res.update({"plaus_liberada": st.mediana_iiq(lib), "plaus_controle": st.mediana_iiq(ctl), "wilcoxon_h2": w, "h2": h2})
    ind = exp.groupby(["codigo_crianca", "origem", "especialista"])["justificam"].first().reset_index()
    p45 = {o: float(np.mean(ind[ind.origem == o].justificam >= 4)) if (ind.origem == o).any() else float("nan")
           for o in ("liberada", "controle")}
    comp = st.mediana_iiq(media[media.origem == "liberada"].compreensivel)
    abst = a[a.decisao_cefc == "ABSTER"]
    fr = float(np.mean(abst.caso_fronteira.astype(str).str.lower().str.startswith("s"))) if len(abst) else float("nan")
    lib_ind = ind[ind.origem == "liberada"].pivot_table(index="codigo_crianca", columns="especialista",
                                                         values="justificam", aggfunc="first")
    kap = float("nan")
    if lib_ind.shape[1] >= 2:
        c1, c2 = lib_ind.columns[:2]
        pp = lib_ind[[c1, c2]].dropna()
        if len(pp) >= 2:
            kap = st.kappa_ponderado(pp[c1].astype(int), pp[c2].astype(int), k=5)
    res.update({"p45": p45, "compreensibilidade": comp, "fronteira": fr, "kappa_plausibilidade": kap})
    for k, v in (("plaus_liberada", res["plaus_liberada"]), ("plaus_controle", res["plaus_controle"]),
                 ("compreensibilidade", comp)):
        out.valor(f"etapa1b_{k}", v[0], 1, texto=fmt_miq(*v))
    out.valor("etapa1b_diferenca", w["mediana_diferenca"], 1, texto=fmt_miq(w["mediana_diferenca"], *w["iiq_diferenca"]))
    out.valor("etapa1b_wilcoxon_p", w["p"], 3)
    out.valor("etapa1b_h2", None, texto=h2)
    out.valor("etapa1b_p45_liberada", p45["liberada"], 1, True)
    out.valor("etapa1b_p45_controle", p45["controle"], 1, True)
    out.valor("etapa1b_fronteira", fr, 1, True)
    out.valor("etapa1b_kappa_plausibilidade", kap, 2)
    linhas += [["Plausibilidade das explicações liberadas (mediana [IIQ])", fmt_miq(*res["plaus_liberada"])],
               ["Plausibilidade das explicações-controle (mediana [IIQ])", fmt_miq(*res["plaus_controle"])],
               ["Diferença pareada, liberada menos controle (mediana [IIQ])",
                fmt_miq(w["mediana_diferenca"], *w["iiq_diferenca"])],
               [r"Teste dos postos sinalizados de Wilcoxon, unilateral ($p$; H2)", fmt_p(w["p"])],
               [r"Explicações liberadas com nota 4 ou 5 em plausibilidade (\%)", fmt(p45["liberada"], 1, True)],
               [r"Explicações-controle com nota 4 ou 5 em plausibilidade (\%)", fmt(p45["controle"], 1, True)],
               ["Compreensibilidade das explicações liberadas (mediana [IIQ])", fmt_miq(*comp)],
               [r"Abstenções julgadas casos de fronteira (\%)", fmt(fr, 1, True)],
               [r"\textit{Kappa} ponderado entre especialistas na plausibilidade", fmt(kap, 2)],
               [r"\midrule"]]
    # análise secundária: erro do nível por decisão do CEFC
    d = _niveis(pasta)
    if d is not None:
        sec = {}
        for k, rot, f, casas, pct in (("acuracia", "Acurácia do nível", st.acuracia, 1, True),
                                      ("mae", "Erro absoluto médio", st.mae, 2, False),
                                      ("acerto1", "Acerto em até um nível", st.acerto_1, 1, True),
                                      ("acuracia_bin", "Acurácia binária", st.acuracia_binaria, 1, True)):
            vals = {}
            for dec in ("EXPLICAR", "ABSTER"):
                m = d.decisao_cefc == dec
                vals[dec] = f(d.y_ref[m].to_numpy(int), d.nivel_previsto[m].to_numpy(int)) if m.any() else float("nan")
                out.valor(f"etapa1b_{k}_{dec.lower()}", vals[dec], casas, pct)
            sec[k] = vals
            unid = r"(\%)" if pct else "(níveis)"
            linhas.append([f"{rot} com decisão \\textsc{{Explicar}} / \\textsc{{Abster}} {unid}",
                           f"{fmt(vals['EXPLICAR'], casas, pct)} / {fmt(vals['ABSTER'], casas, pct)}"])
        ind_e = (d.decisao_cefc == "EXPLICAR").to_numpy()
        if ind_e.any() and (~ind_e).any():
            def dif(yr, yp, e):
                e = e.astype(bool)
                if e.all() or (~e).all():
                    return float("nan")
                return st.mae(yr[~e], yp[~e]) - st.mae(yr[e], yp[e])
            dd = st.bootstrap_ic(dif, d.y_ref.to_numpy(int), d.nivel_previsto.to_numpy(int), ind_e.astype(int))
            sec["diferenca_mae_abster_menos_explicar"] = dd
            out.valor("etapa1b_diferenca_mae", dd[0], 2, texto=fmt_ic(*dd))
        res["erro_por_decisao"] = sec
    out.tabela("tab_etapa1b", linhas)
    return res


# ------------------------------------------------------------------------------ Etapa 1c
def etapa1c(pasta: Path, out: Saida) -> dict:
    iv = _ler(pasta, "ivc_etapa1c.csv")
    if iv is None:
        return {"executada": False}
    por_rodada = {}
    for rod, df in iv.groupby("rodada"):
        hist = {}
        for h, dh in df.groupby("kappa_historia"):
            N = dh.especialista.nunique()
            ivcs = {i: st.ivc_item(dh[i]) for i in ITENS_IVC}
            kap = {i: st.kappa_modificado(v, N) for i, v in ivcs.items()}
            media = float(np.mean(list(ivcs.values())))
            hist[h] = {"n_especialistas": int(N), "ivc": ivcs, "kappa_mod": kap, "ivc_media": media,
                       "h3": all(v >= 0.78 for v in ivcs.values()) and media >= 0.90}
        resumo = {}
        for i in ITENS_IVC:
            hmin = min(hist, key=lambda h: hist[h]["ivc"][i])
            resumo[i] = (hist[hmin]["ivc"][i], hist[hmin]["kappa_mod"][i])
        por_rodada[int(rod)] = {"historias": hist, "min_por_item": resumo,
                                "ivc_media_min": min(h["ivc_media"] for h in hist.values()),
                                "prop_h3": float(np.mean([h["h3"] for h in hist.values()]))}
    linhas = []
    for j, i in enumerate(ITENS_IVC, 1):
        lin = [str(j)]
        for rod in (1, 2):
            r = por_rodada.get(rod)
            lin += [fmt(r["min_por_item"][i][0], 2), fmt(r["min_por_item"][i][1], 2)] if r else ["---", "---"]
        linhas.append(lin)
    lin_m, lin_h = [r"$\mathrm{IVC}_{\text{média}}$"], [r"Histórias que atendem aos critérios de H3 (\%)"]
    for rod in (1, 2):
        r = por_rodada.get(rod)
        lin_m += [fmt(r["ivc_media_min"], 2) if r else "---", "---"]
        lin_h += [fmt(r["prop_h3"], 1, True) if r else "---", "---"]
        if r:
            out.valor(f"etapa1c_r{rod}_ivc_media_min", r["ivc_media_min"], 2)
            out.valor(f"etapa1c_r{rod}_prop_h3", r["prop_h3"], 1, True)
    out.tabela("tab_etapa1c", linhas + [[r"\midrule"], lin_m, lin_h])
    return {"rodadas": por_rodada}


# ------------------------------------------------------------------------------ Etapa 1d
def etapa1d(pasta: Path, out: Saida, marsoch: Path | None) -> dict:
    tc = _ler(pasta, "teste_cego_base.csv")
    if tc is None or marsoch is None or not Path(marsoch).exists():
        return {"executada": False}
    base = pd.read_csv(marsoch, usecols=["id", "nivel_matriz"]).rename(columns={"id": "id_registro"})
    t = tc.merge(base, on="id_registro")
    t["plaus"] = t.plausivel.astype(str).str.lower().str.startswith("s")
    res, linhas = {"n_registros": int(t.id_registro.nunique())}, []
    grupos = [(e, t[t.especialista == e]) for e in sorted(t.especialista.unique())] + [("Todos", t)]
    for nome, g in grupos:
        k = st.bootstrap_ic(st.kappa_ponderado, g.nivel_matriz.to_numpy(int), g.nivel_atribuido.to_numpy(int))
        a1 = st.acerto_1(g.nivel_matriz, g.nivel_atribuido)
        pl = float(g.plaus.mean())
        res[nome] = {"kappa": k, "acerto1": a1, "plausiveis": pl, "n": int(len(g))}
        chave = "todos" if nome == "Todos" else nome
        out.valor(f"etapa1d_kappa_{chave}", k[0], 2, texto=fmt_ic(*k))
        out.valor(f"etapa1d_acerto1_{chave}", a1, 1, True)
        out.valor(f"etapa1d_plausiveis_{chave}", pl, 1, True)
        if nome == "Todos":
            linhas.append([r"\midrule"])
        linhas.append([nome, fmt_ic(*k), fmt(a1, 1, True), fmt(pl, 1, True)])
    out.valor("etapa1d_n_registros", res["n_registros"], texto=str(res["n_registros"]))
    out.tabela("tab_etapa1d", linhas)
    return res


# ------------------------------------------------------------------------------ Etapa 2
def ppc(linha) -> float:
    """PPC_s = 100/6 · Σ I(passo k correto e independente) (Eq. ppc)."""
    return 100 * sum(str(linha[p]).strip().upper() == "I" for p in PASSOS) / len(PASSOS)


def grau_ajuda(linha) -> float:
    """GA_s = (1/6) Σ a_{k,s}: 0 independente; 1 verbal; 2 gestual; 3 modelação; 4 física ou não executado."""
    return float(np.mean([AJUDA.get(str(linha[p]).strip().upper(), 4) for p in PASSOS]))


def etapa2(pasta: Path, out: Saida) -> dict:
    ses = _ler(pasta, "sessoes_etapa2.csv")
    if ses is None:
        return {"executada": False}
    ses["ppc"] = ses.apply(ppc, axis=1)
    ses["ga"] = ses.apply(grau_ajuda, axis=1)
    prin = ses[ses.observador.str.lower() == "principal"].sort_values(["participante", "sessao"])
    ordem = _ler(pasta, "ordem_etapa2.csv")
    fid = _ler(pasta, "fidelidade_etapa2.csv")
    niveis = {}
    d1 = _niveis(pasta)
    if ordem is not None and d1 is not None:
        mapa = dict(zip(d1.codigo_crianca, d1.y_ref))
        niveis = {p: mapa.get(c) for p, c in zip(ordem.participante, ordem.codigo_crianca)}
    res, linhas, linhas2, alertas = {}, [], [], []
    for part, d in prin.groupby("participante"):
        A, B = d[d.fase == "A"].ppc.to_numpy(), d[d.fase == "B"].ppc.to_numpy()
        M, G = d[d.fase == "M"].ppc.to_numpy(), d[d.fase == "G"].ppc.to_numpy()
        if A.size < MIN_SESSOES_A or B.size < MIN_SESSOES_B:
            alertas.append(f"{part}: {A.size} sessões A e {B.size} B (WWC exige ≥ {MIN_SESSOES_A}/{MIN_SESSOES_B})")
        tu = st.tau_u(A, B)
        r = {"nivel": niveis.get(part), "n_A": int(A.size), "n_B": int(B.size),
             "ppc": {f: float(np.mean(x)) if x.size else float("nan") for f, x in (("A", A), ("B", B), ("M", M), ("G", G))},
             "nap": st.nap(A, B), "tau_u": tu, "pnd": st.pnd(A, B)}
        seg = ses[(ses.participante == part) & (ses.observador.str.lower() == "segundo")]
        par = d.merge(seg, on="sessao", suffixes=("", "_2"))
        if len(par):
            a1 = [str(x).upper() for p in PASSOS for x in par[p]]
            a2 = [str(x).upper() for p in PASSOS for x in par[p + "_2"]]
            r.update(ioa=float(np.mean([x == y for x, y in zip(a1, a2)])), ioa_kappa=st.kappa_cohen(a1, a2),
                     ioa_prop_sessoes=float(len(par) / len(d)))
        else:
            r.update(ioa=float("nan"), ioa_kappa=float("nan"), ioa_prop_sessoes=0.0)
        for f in ("A", "B"):
            df = d[d.fase == f]
            for campo, col in (("ga", "ga"), ("latencia", "latencia_s"), ("sobrecarga", "sobrecarga_n")):
                r[f"{campo}_{f}"] = float(df[col].mean()) if len(df) else float("nan")
        fp = fid[fid.participante == part] if fid is not None else None
        r["fidelidade"] = float(fp[CRITERIOS_FIDELIDADE].to_numpy(float).mean()) if fp is not None and len(fp) else float("nan")
        res[part] = r
        p_txt = fmt_p(tu["p"]) + ("*" if tu["corrigido"] else "")
        linhas.append([part, ROMANO.get(r["nivel"], "---"), f"{r['n_A']}/{r['n_B']}", fmt(r["ppc"]["A"], 1),
                       fmt(r["ppc"]["B"], 1), fmt(r["ppc"]["M"], 1), fmt(r["ppc"]["G"], 1), fmt(r["nap"], 2),
                       f"{fmt(tu['tau_u'], 2)} ({p_txt})", fmt(r["pnd"], 1), fmt(r["ioa"], 1, True)])
        linhas2.append([part, fmt(r["ga_A"], 2), fmt(r["ga_B"], 2), fmt(r["latencia_A"], 1), fmt(r["latencia_B"], 1),
                        fmt(r["sobrecarga_A"], 1), fmt(r["sobrecarga_B"], 1), fmt(r["fidelidade"], 1, True)])
        out.valor(f"etapa2_{part}_nap", r["nap"], 2)
        out.valor(f"etapa2_{part}_pnd", r["pnd"], 1)
        out.valor(f"etapa2_{part}_tau_u", tu["tau_u"], 2)
    dados = [{"participante": p, "sessao": s, "fase": f, "ppc": v}
             for p, s, f, v in zip(prin.participante, prin.sessao, prin.fase, prin.ppc)]
    dces = st.bc_smd(dados)
    res["d_ces"] = dces
    if dces.get("bc_smd") == dces.get("bc_smd"):
        out.valor("etapa2_d_ces", dces["bc_smd"], 2)
    linhas.append([r"\midrule"])
    linhas.append([r"\multicolumn{11}{l}{D-CES entre participantes: " + fmt(dces.get("bc_smd"), 2)
                   + r" (IC 95\%: --- a ---; estimativa final por \texttt{scdhlm})}"])
    res["alertas_wwc"] = alertas
    out.tabela("tab_etapa2", linhas)
    out.tabela("tab_etapa2_secundarios", linhas2)
    _exportar_scdhlm(prin, out.destino)
    _figura_linhas_base(prin, out.caminho_figura("linhas_base.pdf"))
    return res


SCRIPT_R = """# D-CES (Pustejovsky, Hedges e Shadish, 2014) para o delineamento de múltiplas linhas de base.
# Requer o pacote scdhlm: install.packages("scdhlm")
library(scdhlm)
d <- read.csv("etapa2_scdhlm.csv")
d$trt <- as.integer(d$phase == "B")
d$session_c <- d$session - max(d$session[d$phase == "A"])
res <- g_mlm(lme(outcome ~ trt, random = ~ 1 | case, data = d, method = "REML"), p_const = c(0, 1),
             r_const = c(1, 0, 1), infotime = 1)
print(summary(res))
CI_g(res)
"""


def _exportar_scdhlm(prin: pd.DataFrame, destino: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    d = prin[prin.fase.isin(["A", "B"])][["participante", "sessao", "fase", "ppc"]].rename(
        columns={"participante": "case", "sessao": "session", "fase": "phase", "ppc": "outcome"})
    d.to_csv(destino / "etapa2_scdhlm.csv", index=False)
    (destino / "etapa2_dces.R").write_text("library(nlme)\n" + SCRIPT_R, encoding="utf-8")


def _figura_linhas_base(prin: pd.DataFrame, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = sorted(prin.participante.unique())
    fig, axs = plt.subplots(len(parts), 1, figsize=(7, 2.1 * len(parts)), sharex=True, squeeze=False)
    for ax, p in zip(axs[:, 0], parts):
        d = prin[prin.participante == p].sort_values("sessao")
        for fase in ("A", "B", "M"):
            df = d[d.fase == fase]
            ax.plot(df.sessao, df.ppc, marker="o" if fase != "M" else "s", color="black", lw=1,
                    mfc="white" if fase == "M" else "black")
        g = d[d.fase == "G"]
        ax.plot(g.sessao, g.ppc, marker="^", ls="none", color="black", mfc="white")
        for f_ant, f_pos in (("A", "B"), ("B", "M")):
            a, b = d[d.fase == f_ant].sessao, d[d.fase == f_pos].sessao
            if len(a) and len(b):
                ax.axvline((a.max() + b.min()) / 2, ls="--", color="gray", lw=1)
        ax.set_ylim(-5, 105)
        ax.set_ylabel(f"{p}\nPPC (%)")
    axs[-1, 0].set_xlabel("Sessão")
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ------------------------------------------------------------------------------ validade social
def validade_social(pasta: Path, out: Saida) -> dict:
    vs = _ler(pasta, "validade_social.csv")
    if vs is None:
        return {"executada": False}
    rot = ["Importância do objetivo", "Facilidade de compreensão da história personalizada",
           "Respeito às sensibilidades da criança", "Aceitabilidade do procedimento", "Intenção de uso ou recomendação"]
    res, linhas = {}, []
    for a, r in zip(AFIRMACOES_VS, rot):
        lin = [r]
        for g in ("responsavel", "especialista"):
            miq = st.mediana_iiq(vs[vs.grupo == g][a])
            res[f"{a}_{g}"] = miq
            out.valor(f"validade_social_{a}_{g}", miq[0], 1, texto=fmt_miq(*miq))
            lin.append(fmt_miq(*miq))
        linhas.append(lin)
    out.tabela("tab_validade_social", linhas)
    return res


def analisar(pasta_dados: str | Path, pasta_saida: str | Path, marsoch: str | Path | None = None) -> Path:
    pasta = Path(pasta_dados)
    out = Saida(pasta_saida, (pasta / MARCA_FICTICIO).exists())
    res = {"participantes": participantes(pasta, out), "etapa1a": etapa1a(pasta, out), "etapa1b": etapa1b(pasta, out),
           "etapa1c": etapa1c(pasta, out), "etapa1d": etapa1d(pasta, out, Path(marsoch) if marsoch else None),
           "etapa2": etapa2(pasta, out), "validade_social": validade_social(pasta, out)}
    caminho = out.gravar({"resultados": res})
    (Path(pasta_saida) / "resultados_detalhados.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return caminho
