"""Agregação dos blocos do CEFC nas tabelas da tese (todas as contas a partir das observações)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .blocos import NOMES_EXPLICADORES

ROTULOS_FALHA = {
    "none": "Sem falha",
    "insufficient_sampling": "Amostragem insuficiente",
    "background_corruption": "Corrupção da referência",
    "invalid_neighborhood": "Vizinhança inválida",
    "surrogate_misspecification": "Substituto mal especificado",
    "input_noise": "Ruído na entrada",
}

ROTULOS_ESTUDO = [
    ("full", "Critério principal"),
    ("study_faith_threshold_010", "Limiar de fidelidade 0,10"),
    ("study_faith_threshold_020", "Limiar de fidelidade 0,20"),
    ("study_faith_weight_035", "Peso da fidelidade 0,35"),
    ("study_faith_weight_075", "Peso da fidelidade 0,75"),
    ("study_topk_1", "Uma variável de maior atribuição"),
    ("study_topk_5", "Cinco variáveis de maior atribuição"),
    ("study_error_thresholds_strict", "Limiares estritos"),
    ("study_error_thresholds_relaxed", "Limiares permissivos"),
    ("study_target_no_stability", "Critério sem $I(x)$"),
    ("study_detector_no_stability", r"Detector sem $z_{\mathrm{stab}}$"),
    ("study_target_no_stability_no_detector_stability",
     r"Critério sem $I(x)$ e detector sem $z_{\mathrm{stab}}$"),
    ("study_matched_audit_128", "Auditoria com 128 amostras"),
    ("study_audit_four_repetitions", "Auditoria com quatro réplicas"),
    ("study_audit_sigma_005", "Auditoria com desvio 0,05"),
    ("study_clean_reference", "Referência limpa $R_0$"),
]

ROTULOS_COMPARADOR = [
    ("full", "CEFC"),
    ("no_abstention", "Sem abstenção"),
    ("fixed_threshold", "Limiar fixo (0,5)"),
    ("random_gate", "Portão aleatório (mesma cobertura)"),
    ("certified_block_random_gate", "Portão aleatório nos blocos certificados"),
    ("predictive_confidence", "Confiança preditiva"),
    ("supervised_prediction_uncertainty", "Confiança preditiva supervisionada"),
    ("compact_uncertainty_stability", r"Detector compacto ($z_{\mathrm{pred}}$, $z_{\mathrm{stab}}$)"),
    ("ltt_bonferroni", r"\textit{Learn then Test} (Bonferroni)"),
    ("no_calibration", "Sem calibração"),
    ("platt_calibration", "Calibração de Platt"),
    ("histogram_calibration", "Calibração por histograma"),
    ("no_prediction_uncertainty", r"Sem $z_{\mathrm{pred}}$"),
    ("no_support", r"Sem $z_{\mathrm{sup}}$"),
    ("no_concentration", r"Sem $z_{\mathrm{conc}}$"),
    ("no_stability", r"Sem $z_{\mathrm{stab}}$"),
    ("no_faithfulness_signal", r"Sem $z_{\mathrm{faith}}$"),
    ("no_surrogate_error", r"Sem $z_{\mathrm{surr}}$"),
]
SEM_CERTIFICADO = {"no_abstention", "fixed_threshold", "random_gate", "certified_block_random_gate"}
SEM_DECISAO_POR_OBS = {"random_gate", "certified_block_random_gate"}


def chave(metodo: str, alpha: float) -> str:
    return f"{metodo}@{float(alpha):.17g}"


class ResultadosCEFC:
    def __init__(self, blocos: list[dict], alpha: float = 0.15):
        self.alpha = alpha
        self.blocos = sorted(blocos, key=lambda b: (b["explicador"], b["dobra"]))
        s, r, x = [], [], []
        for b in self.blocos:
            for row in b["summary_rows"]:
                s.append({**row, "dobra": b["dobra"], "explicador": b["explicador"]})
            idx = np.asarray(b["idx_teste"])
            for row in b["raw_rows"]:
                d = json.loads(row["method_decisions_json"])
                r.append({**{k: row.get(k) for k in (
                    "instance", "fault", "fault_level", "failure", "risk", "clean_reference_failure",
                    "explanation_seconds", "criterion_seconds", "signals_seconds",
                    "explainer_predict_rows", "explainer_predict_calls", "prediction_probability",
                    "attribution_vector_json")},
                    "dobra": b["dobra"], "explicador": b["explicador"],
                    "idx_base": int(idx[int(row["instance"])]), "decisoes": d})
            for row in b["external_shift_rows"]:
                d = json.loads(row["method_decisions_json"])
                x.append({"dobra": b["dobra"], "explicador": b["explicador"],
                          "instance": row["instance"], "fault": row["fault"],
                          "fault_level": row["fault_level"], "failure": row["failure"],
                          "cenario": row.get("shift_scenario"), "decisoes": d})
        self.S = pd.DataFrame(s)
        self.R = pd.DataFrame(r)
        self.X = pd.DataFrame(x)
        self.explicadores = [e for e in NOMES_EXPLICADORES if e in set(self.R["explicador"])]
        self.dobras = sorted(set(self.R["dobra"]))

    # ------------------------------------------------------------------ utilidades
    def aceitos(self, R: pd.DataFrame, metodo: str) -> np.ndarray:
        k = chave(metodo, self.alpha)
        return np.array([bool(d[k]["accepted"]) for d in R["decisoes"]])

    def riscos(self, R: pd.DataFrame, metodo: str) -> np.ndarray:
        k = chave(metodo, self.alpha)
        return np.array([np.nan if d[k].get("risk") is None else float(d[k]["risk"])
                         for d in R["decisoes"]])

    def falhas_estudo(self, R: pd.DataFrame, metodo: str) -> np.ndarray:
        if metodo == "full":
            return R["failure"].to_numpy(int)
        k = chave(metodo, self.alpha)
        return np.array([int(d[k]["failure"]) for d in R["decisoes"]])

    def linha_resumo(self, e: str, k: int, metodo: str) -> pd.Series:
        q = self.S[(self.S.explicador == e) & (self.S.dobra == k) & (self.S.method == metodo)
                   & np.isclose(self.S.alpha.astype(float), self.alpha)]
        if len(q) != 1:
            raise KeyError(f"resumo ausente: {e} k={k} {metodo} ({len(q)})")
        return q.iloc[0]

    def bootstrap(self, R: pd.DataFrame, numerador: np.ndarray, denominador: np.ndarray,
                  B: int, semente: int) -> tuple[float, float]:
        """IC 95% percentil, reamostrando instâncias originais de teste (estratificado por dobra),
        com todas as suas variantes de falha."""
        cl = R["dobra"].astype(str) + ":" + R["instance"].astype(str)
        codes, uniq = pd.factorize(cl, sort=True)
        num = np.bincount(codes, weights=numerador, minlength=len(uniq))
        den = np.bincount(codes, weights=denominador, minlength=len(uniq))
        ch = (tuple(uniq), B, semente)
        if not hasattr(self, "_pesos"):
            self._pesos = {}
        if ch not in self._pesos:
            dob = np.array([int(u.split(":")[0]) for u in uniq])
            rng = np.random.default_rng(semente)
            W = np.zeros((B, len(uniq)))
            for k in np.unique(dob):
                pos = np.flatnonzero(dob == k)
                W[:, pos] = rng.multinomial(len(pos), np.full(len(pos), 1.0 / len(pos)), size=B)
            self._pesos = {ch: W}  # mantém só o último (memória)
        W = self._pesos[ch]
        est = (W @ num) / np.maximum(W @ den, 1e-300)
        return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))

    # --------------------------------------------------------------- tabelas
    def certificacao_por_bloco(self) -> pd.DataFrame:
        linhas = []
        for e in self.explicadores:
            for k in self.dobras:
                s = self.linha_resumo(e, k, "full")
                R = self.R[(self.R.explicador == e) & (self.R.dobra == k)]
                A = self.aceitos(R, "full")
                Y = R["failure"].to_numpy(int)
                linhas.append({
                    "explicador": e, "dobra": k,
                    "m_gate": int(s["meta_gate_total_independent"]),
                    "n": int(s["meta_gate_accepted_calibration"]),
                    "k": int(s["meta_gate_certification_failures"]),
                    "U": float(s["meta_gate_upper_bound"]),
                    "certificado": bool(s["meta_gate_certified"]),
                    "t_estrela": float(s["meta_gate_selection_threshold"]),
                    "motivo": s["meta_gate_rejection_reason"],
                    "N_e": int(len(R)),
                    "cobertura": float(A.mean()),
                    "uvefr": float(np.mean(Y * A)),
                    "risco_aceito": float(Y[A].mean()) if A.any() else float("nan"),
                    "abstencao_total": bool(not A.any()),
                    "prevalencia_erro": float(Y.mean()),
                    "aurc_e": float(s["aurc_e"]),
                    "cobertura_resumo": float(s["explanation_coverage"]),
                    "uvefr_resumo": float(s["uvefr"]),
                })
        return pd.DataFrame(linhas)

    def por_explicador(self, B: int, semente: int) -> pd.DataFrame:
        cb = self.certificacao_por_bloco()
        linhas = []
        for e in self.explicadores:
            c = cb[cb.explicador == e]
            R = self.R[self.R.explicador == e]
            A = self.aceitos(R, "full").astype(float)
            Y = R["failure"].to_numpy(float)
            lo_u, hi_u = self.bootstrap(R, Y * A, np.ones(len(R)), B, semente)
            lo_c, hi_c = self.bootstrap(R, A, np.ones(len(R)), B, semente + 1)
            cert = c[c.certificado]
            linhas.append({
                "explicador": e, "nome": NOMES_EXPLICADORES[e],
                "variantes_por_instancia": int(len(R) / (700 * len(self.dobras))) if len(R) % 700 == 0 else
                float(len(R) / max(1, len(set(zip(R.dobra, R.instance))))),
                "N_e_total": int(len(R)),
                "m_gate": c.m_gate.mean(), "n": c.n.mean(), "k": c.k.mean(),
                "t_estrela": cert.t_estrela.mean() if len(cert) else float("nan"),
                "U": c.U.mean(), "dobras_certificadas": int(c.certificado.sum()),
                "cobertura": c.cobertura.mean(), "uvefr": c.uvefr.mean(),
                "risco_aceito": float(np.nanmean(c.risco_aceito)) if c.risco_aceito.notna().any() else float("nan"),
                "risco_aceito_agregado": float((Y * A).sum() / A.sum()) if A.sum() else float("nan"),
                "aurc_e": c.aurc_e.mean(), "prevalencia_erro": c.prevalencia_erro.mean(),
                "uvefr_ic_inf": lo_u, "uvefr_ic_sup": hi_u, "cobertura_ic_inf": lo_c, "cobertura_ic_sup": hi_c,
                "uvefr_igual_C_vezes_R": bool(np.isclose(np.mean(Y * A),
                                                         A.mean() * ((Y * A).sum() / A.sum())))
                if A.sum() else bool(np.mean(Y * A) == 0),
            })
        return pd.DataFrame(linhas)

    def escolher_explicador(self, tab: pd.DataFrame) -> tuple[str, str]:
        regra = ("maior cobertura média entre os explicadores com risco aceito agregado <= alpha e ao "
                 "menos uma dobra certificada; empate -> menor UVEFR")
        ok = tab[(tab.dobras_certificadas > 0) & (tab.risco_aceito_agregado <= self.alpha)]
        if len(ok):
            e = ok.sort_values(["cobertura", "uvefr"], ascending=[False, True]).iloc[0]["explicador"]
        else:
            e = tab.sort_values(["uvefr", "cobertura"], ascending=[True, False]).iloc[0]["explicador"]
            regra += " (nenhum elegível: menor UVEFR)"
        return str(e), regra

    def por_falha(self, e: str) -> pd.DataFrame:
        R = self.R[self.R.explicador == e]
        A = self.aceitos(R, "full")
        Y = R["failure"].to_numpy(int)
        linhas = []
        for (f, lv), g in R.groupby(["fault", "fault_level"]):
            m = R.index.isin(g.index)
            linhas.append({"falha": f, "severidade": float(lv), "N": int(m.sum()),
                           "cobertura": float(A[m].mean()), "uvefr": float(np.mean(Y[m] * A[m])),
                           "prevalencia_erro": float(Y[m].mean()),
                           "risco_aceito": float(Y[m][A[m]].mean()) if A[m].any() else float("nan")})
        return pd.DataFrame(linhas)

    def sensibilidade(self, e: str) -> pd.DataFrame:
        R = self.R[self.R.explicador == e]
        Y0 = self.falhas_estudo(R, "full")
        linhas = []
        for m, rot in ROTULOS_ESTUDO:
            Ym = self.falhas_estudo(R, m)
            A = self.aceitos(R, m)
            res = [self.linha_resumo(e, k, m) for k in self.dobras]
            linhas.append({"estudo": m, "rotulo": rot, "prevalencia_erro": float(Ym.mean()),
                           "concordancia": float(np.mean(Ym == Y0)),
                           "cobertura": float(np.mean([r["explanation_coverage"] for r in res])),
                           "uvefr": float(np.mean([r["uvefr"] for r in res])),
                           "uvefr_obs": float(np.mean(Ym * A)),
                           "aurc_e": float(np.mean([r["aurc_e"] for r in res])),
                           "dobras_certificadas": int(sum(bool(r["meta_gate_certified"]) for r in res))})
        return pd.DataFrame(linhas)

    def comparadores(self, e: str, B: int, semente: int) -> pd.DataFrame:
        R = self.R[self.R.explicador == e].reset_index(drop=True)
        Y = R["failure"].to_numpy(float)
        A0 = self.aceitos(R, "full")
        ones = np.ones(len(R))
        rng = np.random.default_rng(semente)
        desempate = rng.random(len(R))
        linhas = []
        for m, rot in ROTULOS_COMPARADOR:
            res = [self.linha_resumo(e, k, m) for k in self.dobras]
            lin = {"metodo": m, "rotulo": rot,
                   "dobras_certificadas": (None if m in SEM_CERTIFICADO else
                                           int(sum(bool(r["meta_gate_certified"]) for r in res))),
                   "cobertura": float(np.mean([r["explanation_coverage"] for r in res])),
                   "uvefr": float(np.mean([r["uvefr"] for r in res])),
                   "risco_aceito": float(np.nanmean([r["accepted_explanation_failure_risk"] for r in res]))
                   if any(pd.notna(r["accepted_explanation_failure_risk"]) for r in res) else float("nan"),
                   "aurc_e": float(np.nanmean([r["aurc_e"] for r in res]))
                   if any(pd.notna(r["aurc_e"]) for r in res) else float("nan")}
            if m != "full" and m not in SEM_DECISAO_POR_OBS:
                Am = self.aceitos(R, m)
                d = Y * A0 - Y * Am
                lin["dif_uvefr_ponto_operacao"] = float(d.mean())
                lin["dif_ic_inf"], lin["dif_ic_sup"] = self.bootstrap(R, d, ones, B, semente + 7)
                rk = self.riscos(R, m)
                if np.isfinite(rk).all():
                    Ap = np.zeros(len(R), bool)
                    for k in self.dobras:
                        pos = np.flatnonzero(R["dobra"].to_numpy() == k)
                        n_acc = int(A0[pos].sum())
                        ordem = pos[np.lexsort((desempate[pos], rk[pos]))]
                        Ap[ordem[:n_acc]] = True
                    dp = Y * A0 - Y * Ap
                    lin["dif_uvefr_cobertura_pareada"] = float(dp.mean())
                    lin["dif_par_ic_inf"], lin["dif_par_ic_sup"] = self.bootstrap(R, dp, ones, B, semente + 11)
                    lin["cobertura_pareada"] = float(Ap.mean())
            linhas.append(lin)
        return pd.DataFrame(linhas)

    def decomposicao(self, explicadores: list[str] | None = None) -> dict:
        cb = self.certificacao_por_bloco()
        if explicadores is not None:
            cb = cb[cb.explicador.isin(explicadores)]
        w = cb["N_e"] / cb["N_e"].sum()
        u_no = cb["prevalencia_erro"]
        total = float((w * (u_no - cb["uvefr"])).sum())
        nao = float((w * u_no * (~cb["certificado"])).sum())
        sel = float((w * (u_no - cb["uvefr"]) * cb["certificado"]).sum())
        return {"reducao_total": total, "parcela_blocos_nao_certificados": nao,
                "parcela_selecao_blocos_certificados": sel,
                "uvefr_sem_abstencao": float((w * u_no).sum()), "uvefr_cefc": float((w * cb["uvefr"]).sum())}

    def robustez(self) -> pd.DataFrame:
        linhas = []
        for e in self.explicadores:
            R = self.R[(self.R.explicador == e) & (self.R.fault == "none")]
            A = self.aceitos(R, "full")
            Y = R["failure"].to_numpy(int)
            linhas.append({"explicador": e, "cenario": "sem_falha", "falha": "none", "severidade": 0.0,
                           "N": len(R), "cobertura": float(A.mean()), "uvefr": float(np.mean(Y * A)),
                           "prevalencia_erro": float(Y.mean()),
                           "risco_aceito": float(Y[A].mean()) if A.any() else float("nan")})
            X = self.X[self.X.explicador == e]
            for (cen, f, lv), g in X.groupby(["cenario", "fault", "fault_level"]):
                k = chave("shift_external_" + str(cen), self.alpha)
                A = np.array([bool(d[k]["accepted"]) for d in g["decisoes"]])
                Y = g["failure"].to_numpy(int)
                linhas.append({"explicador": e, "cenario": cen, "falha": f, "severidade": float(lv),
                               "N": len(g), "cobertura": float(A.mean()), "uvefr": float(np.mean(Y * A)),
                               "prevalencia_erro": float(Y.mean()),
                               "risco_aceito": float(Y[A].mean()) if A.any() else float("nan")})
        return pd.DataFrame(linhas)

    def custo(self) -> pd.DataFrame:
        linhas = []
        for e in self.explicadores:
            R = self.R[self.R.explicador == e]
            A = self.aceitos(R, "full")
            t_op = (R["explanation_seconds"] + R["signals_seconds"]).to_numpy(float)
            blocos = [b for b in self.blocos if b["explicador"] == e]
            consultas, obs = 0.0, 0.0
            for b in blocos:
                s = b["summary_rows"][0]
                consultas += float(s.get("query_explanation_rows", 0)) + float(s.get("query_signals_rows", 0))
                obs += float(s["test_observation_rows"]) + float(s["calibration_observation_rows"]) \
                    + float(len(b["external_shift_rows"]))
            linhas.append({
                "explicador": e, "nome": NOMES_EXPLICADORES[e],
                "consultas_por_explicacao_explicador": float(R["explainer_predict_rows"].mean()),
                "consultas_por_explicacao_operacional": consultas / obs if obs else float("nan"),
                "segundos_por_explicacao": float(t_op.mean()),
                "segundos_por_explicacao_liberada": float(t_op.sum() / A.sum()) if A.sum() else float("nan"),
                "segundos_auditoria_criterio_por_explicacao": float(R["criterion_seconds"].mean()),
                "segundos_bloco_medio": float(np.mean([b["segundos"] for b in blocos])),
            })
        return pd.DataFrame(linhas)

    def decisao_registros(self, e: str) -> pd.DataFrame:
        """Decisão do CEFC por registro de teste na condição sem falha (operação)."""
        R = self.R[(self.R.explicador == e) & (self.R.fault == "none")]
        A = self.aceitos(R, "full")
        return pd.DataFrame({"idx_base": R["idx_base"].to_numpy(int), "dobra": R["dobra"].to_numpy(int),
                             "aceito": A, "risco": R["risk"].to_numpy(float),
                             "erro_explicacao": R["failure"].to_numpy(int)})

    def curva_risco_cobertura(self, e: str, B: int, semente: int, pontos: int = 100) -> pd.DataFrame:
        R = self.R[self.R.explicador == e].reset_index(drop=True)
        Y = R["failure"].to_numpy(float)
        rk = R["risk"].to_numpy(float)
        rng = np.random.default_rng(semente)
        desempate = rng.random(len(R))
        ordens = {k: np.flatnonzero(R["dobra"].to_numpy() == k) for k in self.dobras}
        ordens = {k: p[np.lexsort((desempate[p], rk[p]))] for k, p in ordens.items()}
        linhas = []
        for c in np.linspace(0.01, 1.0, pontos):
            A = np.zeros(len(R))
            for k, p in ordens.items():
                A[p[:max(1, int(np.ceil(c * len(p))))]] = 1.0
            risco = float((Y * A).sum() / A.sum())
            lo, hi = self.bootstrap(R, Y * A, A, B, semente + 3)
            linhas.append({"explicador": e, "cobertura": float(A.mean()), "risco": risco,
                           "ic_inf": lo, "ic_sup": hi})
        return pd.DataFrame(linhas)


def carregar_blocos(diretorio: Path) -> list[dict]:
    import pickle
    out = []
    for f in sorted(Path(diretorio).glob("*_k*.pkl")):
        with open(f, "rb") as fh:
            out.append(pickle.load(fh))
    return out
