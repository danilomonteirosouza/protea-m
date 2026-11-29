"""Análises da validação clínica: Etapas 1a, 1b, 1c, 2 e validade social.

Entrada: uma pasta com os formulários preenchidos (nomes dos modelos em ``modelos/``) e
``predicoes_protea.csv`` (gerado por ``python -m protea_m prever``). Saída: ``valores.json``,
``tabelas/*.tex`` (corpos das tabelas da tese) e ``figuras/*.pdf``.

Uso: ``python -m protea_m clinico analisar --dados <pasta> --saida <pasta>``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import estatistica as st
from .formularios import AFIRMACOES_VS, CRITERIOS_FIDELIDADE, ITENS_IVC, PASSOS
from .saida import MARCA_FICTICIO, Saida, fmt, fmt_ic, fmt_miq

ROMANO = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII"}


def _ler(pasta: Path, nome: str) -> pd.DataFrame | None:
    p = pasta / nome
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"codigo_crianca": str, "especialista": str, "participante": str})
    return df if len(df) else None


# ------------------------------------------------------------------------------ Etapa 1a
def etapa1a(pasta: Path, out: Saida, marsoch: Path | None = None) -> dict:
    col, sor, pred = _ler(pasta, "coleta_etapa1a.csv"), _ler(pasta, "sorteio_etapa1a.csv"), \
        _ler(pasta, "predicoes_protea.csv")
    if col is None or sor is None or pred is None:
        return {"executada": False}
    niv = col.set_index(["codigo_crianca", "especialista"])["nivel_atribuido"]
    d = sor.merge(pred, on="codigo_crianca")
    d["y_ref"] = [int(niv[(c, e)]) for c, e in zip(d.codigo_crianca, d.especialista_referencia)]
    d["y_ent"] = [int(niv[(c, e)]) for c, e in zip(d.codigo_crianca, d.especialista_entrada)]
    yhat, yref, yent = d.nivel_previsto.to_numpy(int), d.y_ref.to_numpy(int), d.y_ent.to_numpy(int)
    metricas = [("kappa", "Kappa ponderado quadrático", st.kappa_ponderado, 2, False),
                ("mae", "Erro absoluto médio (níveis)", st.mae, 2, False),
                ("acerto1", r"Acerto em até um nível (\%)", st.acerto_1, 1, True),
                ("acuracia", r"Acurácia (\%)", st.acuracia, 1, True),
                ("acuracia_bin", r"Acurácia binária (\%)", st.acuracia_binaria, 1, True)]
    linhas, res = [], {"n": int(len(d))}
    for chave, rot, f, casas, pct in metricas:
        e1 = st.bootstrap_ic(f, yref, yhat)
        e2 = st.bootstrap_ic(f, yref, yent)
        res[chave] = {"sistema": e1, "especialistas": e2}
        out.valor(f"etapa1a_{chave}_sistema", e1[0], casas, pct, fmt_ic(*e1, casas, pct))
        out.valor(f"etapa1a_{chave}_especialistas", e2[0], casas, pct, fmt_ic(*e2, casas, pct))
        rot_tex = rot.replace("Kappa", r"\textit{Kappa}")
        linhas.append([rot_tex, fmt_ic(*e1, casas, pct), fmt_ic(*e2, casas, pct)])
    out.tabela("tab_etapa1a", linhas)
    h1 = st.regra_h1(res["kappa"]["sistema"][1], res["kappa"]["sistema"][2])
    res["h1"] = h1
    out.valor("etapa1a_h1", None, texto=h1)
    # consenso (análise complementar)
    cons = _ler(pasta, "consenso_etapa1a.csv")
    if cons is not None:
        dc = d.merge(cons, on="codigo_crianca")
        res["consenso"] = {k: st.bootstrap_ic(f, dc.nivel_consenso.to_numpy(int), dc.nivel_previsto.to_numpy(int))
                           for k, _, f, _, _ in metricas}
        for k, _, _, casas, pct in metricas:
            out.valor(f"etapa1a_{k}_consenso", res["consenso"][k][0], casas, pct, fmt_ic(*res["consenso"][k], casas, pct))
    # calibração nos dados reais
    P = d[[f"p{k}" for k in range(1, 8)]].to_numpy(float)
    ybin = st.binario(yref)
    res["calibracao"] = {"brier_bin": st.brier_binario(d.f_binaria, ybin), "ece_bin": st.ece_binario(d.f_binaria, ybin),
                         "brier_7": st.brier_multiclasse(P, yref)}
    for k, v in res["calibracao"].items():
        out.valor(f"etapa1a_{k}", v, 3)
    # matriz de confusão
    M = st.matriz_confusao(yref, yhat)
    res["matriz_confusao"] = M.tolist()
    _figura_confusao(M, out.caminho_figura("confusao_clinica.pdf"))
    # desfecho de tempo (decisão 6 da rodada)
    tem = _ler(pasta, "tempos_etapa1a.csv")
    if tem is not None:
        w = st.wilcoxon_pareado(tem.tempo_manual_min, tem.tempo_protea_min)
        res["tempo"] = {"manual": st.mediana_iiq(tem.tempo_manual_min), "protea": st.mediana_iiq(tem.tempo_protea_min),
                        "wilcoxon": w}
        out.valor("etapa1a_tempo_manual", res["tempo"]["manual"][0], 1, texto=fmt_miq(*res["tempo"]["manual"]))
        out.valor("etapa1a_tempo_protea", res["tempo"]["protea"][0], 1, texto=fmt_miq(*res["tempo"]["protea"]))
        out.valor("etapa1a_tempo_diferenca", w["mediana_diferenca"], 1,
                  texto=fmt_ic(w["mediana_diferenca"], *w["ic95"], 1))
        out.valor("etapa1a_tempo_p", w["p"], 3)
    # teste cego dos especialistas sobre registros sintéticos (validade da base)
    tc = _ler(pasta, "teste_cego_base.csv")
    if tc is not None and marsoch is not None and Path(marsoch).exists():
        base = pd.read_csv(marsoch, usecols=["id", "nivel_matriz"]).rename(columns={"id": "id_registro"})
        t = tc.merge(base, on="id_registro")
        k = st.bootstrap_ic(st.kappa_ponderado, t.nivel_matriz.to_numpy(int), t.nivel_atribuido.to_numpy(int))
        res["teste_cego_base"] = {"n": int(len(t)), "kappa": k}
        out.valor("teste_cego_base_kappa", k[0], 2, texto=fmt_ic(*k))
    return res


def _figura_confusao(M: np.ndarray, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(M, cmap="Blues")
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


def participantes(pasta: Path, out: Saida) -> dict:
    col, sor = _ler(pasta, "coleta_etapa1a.csv"), _ler(pasta, "sorteio_etapa1a.csv")
    ses, esp = _ler(pasta, "sessoes_etapa2.csv"), _ler(pasta, "especialistas.csv")
    if col is None or sor is None:
        return {}
    ref = sor.merge(col, left_on=["codigo_crianca", "especialista_referencia"],
                    right_on=["codigo_crianca", "especialista"])
    grupos = {"etapa1": ref}
    if ses is not None:
        grupos["etapa2"] = ref[ref.codigo_crianca.isin(set(ses.participante))] if "participante" in ses else ref.iloc[:0]
        # na Etapa 2 o código do participante (P1..) é ligado à criança por 'ordem_etapa2.csv' quando houver
        ordem = _ler(pasta, "ordem_etapa2.csv")
        if ordem is not None and "codigo_crianca" in ordem:
            grupos["etapa2"] = ref[ref.codigo_crianca.isin(set(ordem.codigo_crianca))]
    res, linhas = {}, []
    for g, df in grupos.items():
        res[g] = {"n": int(len(df)), "idade": (float(df.idade_meses.mean()), float(df.idade_meses.std(ddof=1)))
                  if len(df) > 1 else (float("nan"), float("nan")),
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
        res["especialistas"] = {"n": int(len(esp)), "anos": (float(a.mean()), float(a.std(ddof=1)))}
    out.tabela("tab_participantes", linhas)
    return res


# ------------------------------------------------------------------------------ Etapa 1b
def etapa1b(pasta: Path, out: Saida) -> dict:
    av, pred, sor, col = (_ler(pasta, n) for n in ("avaliacao_etapa1b.csv", "predicoes_protea.csv",
                                                     "sorteio_etapa1a.csv", "coleta_etapa1a.csv"))
    if av is None or pred is None:
        return {"executada": False}
    res = {}
    n = len(pred)
    n_exp = int((pred.decisao_cefc == "EXPLICAR").sum())
    res["explicar"] = (n_exp, n_exp / n if n else float("nan"))
    linhas = [[r"Crianças com decisão \textsc{Explicar} (n, \%)", f"{n_exp} ({fmt(res['explicar'][1], 1, True)}\\%)"]]
    out.valor("etapa1b_n_explicar", n_exp, texto=str(n_exp))
    if sor is not None and col is not None:
        niv = col.set_index(["codigo_crianca", "especialista"])["nivel_atribuido"]
        d = sor.merge(pred, on="codigo_crianca")
        d["yb"] = st.binario([int(niv[(c, e)]) for c, e in zip(d.codigo_crianca, d.especialista_referencia)])
        for dec, rot in (("EXPLICAR", r"\textsc{Explicar}"), ("ABSTER", r"\textsc{Abster}")):
            m = d.decisao_cefc == dec
            acc = st.acuracia(d.pred_binaria[m], d.yb[m]) if m.any() else float("nan")
            res[f"acuracia_bin_{dec.lower()}"] = acc
            out.valor(f"etapa1b_acuracia_bin_{dec.lower()}", acc, 1, True)
            linhas.append([f"Acurácia binária com decisão {rot} (\\%)", fmt(acc, 1, True)])
    a = av.merge(pred[["codigo_crianca", "decisao_cefc"]], on="codigo_crianca")
    reais = a[(a.decisao_cefc == "EXPLICAR") & (a.explicacao_controle == 0)]
    for campo, rot in (("justificam", "Plausibilidade das explicações (mediana [IIQ])"),
                       ("compreensivel", "Compreensibilidade das explicações (mediana [IIQ])")):
        miq = st.mediana_iiq(reais[campo])
        res[campo] = miq
        out.valor(f"etapa1b_{campo}", miq[0], 1, texto=fmt_miq(*miq))
        linhas.append([rot, fmt_miq(*miq)])
        if campo == "justificam":
            p45 = float(np.mean(reais[campo] >= 4)) if len(reais) else float("nan")
            res["plausibilidade_4_5"] = p45
            out.valor("etapa1b_plausibilidade_4_5", p45, 1, True)
            linhas.append([r"Explicações com nota 4 ou 5 em plausibilidade (\%)", fmt(p45, 1, True)])
    ab = a[a.decisao_cefc == "ABSTER"]
    fr = float(np.mean(ab.caso_fronteira.astype(str).str.lower().str.startswith("s"))) if len(ab) else float("nan")
    res["fronteira"] = fr
    out.valor("etapa1b_fronteira", fr, 1, True)
    linhas.append([r"Abstenções julgadas casos de fronteira (\%)", fmt(fr, 1, True)])
    # κ ponderado entre especialistas (pares de especialistas que avaliaram a mesma criança)
    piv = reais.pivot_table(index="codigo_crianca", columns="especialista", values="justificam", aggfunc="first")
    kap = float("nan")
    if piv.shape[1] >= 2:
        c1, c2 = piv.columns[:2]
        par = piv[[c1, c2]].dropna()
        if len(par) >= 2:
            kap = st.kappa_ponderado(par[c1].astype(int), par[c2].astype(int), k=5)
    res["kappa_plausibilidade"] = kap
    out.valor("etapa1b_kappa_plausibilidade", kap, 2)
    linhas.append([r"\textit{Kappa} ponderado entre especialistas na plausibilidade", fmt(kap, 2)])
    # explicações-controle às cegas (decisão 6): reais × controles
    ctl = a[a.explicacao_controle == 1]
    if len(ctl) and len(reais):
        from scipy import stats as sps
        u = sps.mannwhitneyu(reais.justificam, ctl.justificam, alternative="greater")
        res["controle"] = {"mediana_reais": st.mediana_iiq(reais.justificam), "mediana_controles": st.mediana_iiq(ctl.justificam),
                           "U": float(u.statistic), "p": float(u.pvalue)}
        out.valor("etapa1b_controle_mediana", res["controle"]["mediana_controles"][0], 1,
                  texto=fmt_miq(*res["controle"]["mediana_controles"]))
        out.valor("etapa1b_controle_p", float(u.pvalue), 3)
    out.tabela("tab_etapa1b", linhas)
    return res


# ------------------------------------------------------------------------------ Etapa 1c
def etapa1c(pasta: Path, out: Saida) -> dict:
    iv = _ler(pasta, "ivc_etapa1c.csv")
    if iv is None:
        return {"executada": False}
    res = {}
    por_rodada = {}
    for rod, df in iv.groupby("rodada"):
        hist = {}
        for h, dh in df.groupby("kappa_historia"):
            N = dh.especialista.nunique()
            ivcs = {i: st.ivc_item(dh[i]) for i in ITENS_IVC}
            kap = {i: st.kappa_modificado(v, N) for i, v in ivcs.items()}
            media = float(np.mean(list(ivcs.values())))
            atende = all(v >= 0.78 for v in ivcs.values()) and media >= 0.90
            hist[h] = {"n_especialistas": int(N), "ivc": ivcs, "kappa_mod": kap, "ivc_media": media, "h3": atende}
        resumo = {}
        for i in ITENS_IVC:
            hmin = min(hist, key=lambda h: hist[h]["ivc"][i])
            resumo[i] = (hist[hmin]["ivc"][i], hist[hmin]["kappa_mod"][i])
        por_rodada[int(rod)] = {"historias": hist, "min_por_item": resumo,
                                "ivc_media_min": min(h["ivc_media"] for h in hist.values()),
                                "prop_h3": float(np.mean([h["h3"] for h in hist.values()]))}
    res["rodadas"] = por_rodada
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
    out.tabela("tab_etapa1c", linhas + [["\\midrule"]] + [lin_m, lin_h])
    return res


# ------------------------------------------------------------------------------ Etapa 2
def ppc(linha) -> float:
    """PPC_s = 100/6 · Σ I(passo k correto e independente) (Eq. ppc)."""
    return 100 * sum(str(linha[p]).strip().upper() == "I" for p in PASSOS) / len(PASSOS)


def etapa2(pasta: Path, out: Saida) -> dict:
    ses = _ler(pasta, "sessoes_etapa2.csv")
    if ses is None:
        return {"executada": False}
    ses["ppc"] = ses.apply(ppc, axis=1)
    prin = ses[ses.observador.str.lower() == "principal"].sort_values(["participante", "sessao"])
    fid = _ler(pasta, "fidelidade_etapa2.csv")
    res, linhas, linhas2 = {}, [], []
    for part, d in prin.groupby("participante"):
        A, B = d[d.fase == "A"].ppc.to_numpy(), d[d.fase == "B"].ppc.to_numpy()
        M, G = d[d.fase == "M"].ppc.to_numpy(), d[d.fase == "G"].ppc.to_numpy()
        tu = st.tau_u(A, B)
        r = {"n_A": int(A.size), "n_B": int(B.size), "ppc": {f: float(np.mean(x)) if x.size else float("nan")
                                                              for f, x in (("A", A), ("B", B), ("M", M), ("G", G))},
             "nap": st.nap(A, B), "tau_u": tu, "pnd": st.pnd(A, B)}
        # concordância interobservadores (passo a passo) e kappa
        seg = ses[(ses.participante == part) & (ses.observador.str.lower() == "segundo")]
        par = d.merge(seg, on="sessao", suffixes=("", "_2"))
        if len(par):
            a1 = [str(x).upper() for p in PASSOS for x in par[p]]
            a2 = [str(x).upper() for p in PASSOS for x in par[p + "_2"]]
            r["ioa"] = float(np.mean([x == y for x, y in zip(a1, a2)]))
            r["ioa_kappa"] = st.kappa_cohen(a1, a2)
            r["ioa_prop_sessoes"] = float(len(par) / len(d))
        else:
            r["ioa"] = r["ioa_kappa"] = float("nan")
        for f in ("A", "B"):
            df = d[d.fase == f]
            r[f"latencia_{f}"] = float(df.latencia_s.mean()) if len(df) else float("nan")
            r[f"sobrecarga_{f}"] = float(df.sobrecarga_n.mean()) if len(df) else float("nan")
        if fid is not None:
            fp = fid[fid.participante == part]
            r["fidelidade"] = float(fp[CRITERIOS_FIDELIDADE].to_numpy(float).mean()) if len(fp) else float("nan")
        else:
            r["fidelidade"] = float("nan")
        res[part] = r
        p_txt = fmt(tu["p"], 3) + ("*" if tu["corrigido"] else "")
        linhas.append([part, f"{r['n_A']}/{r['n_B']}", fmt(r["ppc"]["A"], 1), fmt(r["ppc"]["B"], 1),
                       fmt(r["ppc"]["M"], 1), fmt(r["ppc"]["G"], 1), fmt(r["nap"], 2),
                       f"{fmt(tu['tau_u'], 2)} ({p_txt})", fmt(r["pnd"], 1), fmt(r["ioa"], 1, True)])
        linhas2.append([part, fmt(r["latencia_A"], 1), fmt(r["latencia_B"], 1), fmt(r["sobrecarga_A"], 1),
                        fmt(r["sobrecarga_B"], 1), fmt(r["fidelidade"], 1, True)])
        for k in ("nap", "pnd"):
            out.valor(f"etapa2_{part}_{k}", r[k], 2 if k == "nap" else 1)
        out.valor(f"etapa2_{part}_tau_u", tu["tau_u"], 2)
    out.tabela("tab_etapa2", linhas)
    out.tabela("tab_etapa2_secundarios", linhas2)
    dados = [{"participante": p, "sessao": s, "fase": f, "ppc": v}
             for p, s, f, v in zip(prin.participante, prin.sessao, prin.fase, prin.ppc)]
    res["bc_smd"] = st.bc_smd(dados)
    if res["bc_smd"].get("bc_smd") == res["bc_smd"].get("bc_smd"):
        out.valor("etapa2_bc_smd", res["bc_smd"]["bc_smd"], 2)
    _exportar_scdhlm(prin, out.destino / "etapa2_scdhlm.csv")
    _figura_linhas_base(prin, out.caminho_figura("linhas_base.pdf"))
    return res


def _exportar_scdhlm(prin: pd.DataFrame, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    d = prin[prin.fase.isin(["A", "B"])][["participante", "sessao", "fase", "ppc"]].rename(
        columns={"participante": "case", "sessao": "session", "fase": "phase", "ppc": "outcome"})
    d.to_csv(caminho, index=False)


def _figura_linhas_base(prin: pd.DataFrame, caminho: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = sorted(prin.participante.unique())
    fig, axs = plt.subplots(len(parts), 1, figsize=(7, 2.1 * len(parts)), sharex=True, squeeze=False)
    for ax, p in zip(axs[:, 0], parts):
        d = prin[prin.participante == p].sort_values("sessao")
        for fase, mk in (("A", "o"), ("B", "o"), ("M", "s")):
            df = d[d.fase == fase]
            ax.plot(df.sessao, df.ppc, marker=mk, color="black", lw=1, mfc="white" if fase == "M" else "black")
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
    ficticio = (pasta / MARCA_FICTICIO).exists()
    out = Saida(pasta_saida, ficticio)
    res = {"participantes": participantes(pasta, out), "etapa1a": etapa1a(pasta, out, Path(marsoch) if marsoch else None),
           "etapa1b": etapa1b(pasta, out), "etapa1c": etapa1c(pasta, out), "etapa2": etapa2(pasta, out),
           "validade_social": validade_social(pasta, out)}
    caminho = out.gravar({"resultados": res})
    (Path(pasta_saida) / "resultados_detalhados.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return caminho
