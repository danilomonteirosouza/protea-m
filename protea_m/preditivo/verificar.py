"""Conferência das saídas exigidas na seção 4.1 do contrato e da coerência dos números."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TABELAS = ["hiperparametros", "resultados_ordinal", "resultados_ordinal_prob", "resultados_por_nivel",
           "resultados_binaria", "calibracao", "custo", "testes_estatisticos", "resultados_cefc", "cefc_blocos",
           "cefc_por_falha", "cefc_sensibilidade", "cefc_comparadores", "cefc_robustez", "cefc_custo",
           "erro_por_decisao"]
FIGURAS = ["matriz_confusao_ordinal", "roc_binaria", "diagrama_confiabilidade", "fronteira_custo",
           "risco_cobertura"]


def verificar(out: Path, completo: bool = True) -> list[str]:
    problemas = []
    for t in TABELAS:
        if not (out / "tabelas" / f"{t}.tex").exists():
            problemas.append(f"falta tabelas/{t}.tex")
    for f in FIGURAS:
        if not (out / "figuras" / f"{f}.pdf").exists():
            problemas.append(f"falta figuras/{f}.pdf")
    for a in ("valores.json", "manifesto.json", "predicoes_teste.csv", "modelo_operacao/modelo.json"):
        if not (out / a).exists():
            problemas.append(f"falta {a}")
    p = pd.read_csv(out / "predicoes_teste.csv")
    for m, g in p.groupby("modelo"):
        if len(g) != 3500 or g.id.nunique() != 3500:
            problemas.append(f"{m}: {len(g)} predições (esperado 3.500 únicas)")
        if not np.allclose(g[[f"p{c}" for c in range(1, 8)]].sum(1), 1, atol=1e-6):
            problemas.append(f"{m}: distribuições não somam 1")
        if not np.allclose(g.f_binaria, g[["p5", "p6", "p7"]].sum(1), atol=1e-9):
            problemas.append(f"{m}: f_binaria != p5+p6+p7")
        for k, gk in g.groupby("dobra"):
            if len(gk) != 700 or (gk.nivel_verdadeiro >= 5).sum() != 300:
                problemas.append(f"{m} dobra {k}: {len(gk)} registros, {(gk.nivel_verdadeiro >= 5).sum()} simbólicos")
    cb = out / "csv" / "cefc_certificacao_por_bloco.csv"
    if cb.exists():
        c = pd.read_csv(cb)
        if completo and len(c) != 30:
            problemas.append(f"cefc: {len(c)} blocos (esperado 30)")
        for _, r in c.iterrows():
            if r.cobertura > 0 and not np.isclose(r.uvefr, r.cobertura * r.risco_aceito):
                problemas.append(f"UVEFR != C*R_acc em {r.explicador} k{r.dobra}")
            if not r.certificado and r.cobertura > 0:
                problemas.append(f"bloco não certificado liberou explicações: {r.explicador} k{r.dobra}")
            if r.certificado and not (r.U <= 0.15 + 1e-12):
                problemas.append(f"certificado com U > alpha: {r.explicador} k{r.dobra}")
        esperado = {"occlusion": 7, "local_surrogate": 13, "permutation_local": 10, "finite_difference": 4,
                    "lime_official": 13, "kernel_shap_official": 10}
        for _, r in c.iterrows():
            if completo and r.N_e != 700 * esperado[r.explicador]:
                problemas.append(f"N_e {r.explicador} k{r.dobra} = {r.N_e} (esperado {700 * esperado[r.explicador]})")
    v = json.loads((out / "valores.json").read_text(encoding="utf-8"))
    for k, d in v.items():
        if not isinstance(d, dict) or "texto" not in d:
            problemas.append(f"valores.json: chave malformada {k}")
    return problemas


if __name__ == "__main__":  # pragma: no cover
    import sys
    padrao = Path(__file__).resolve().parents[2] / "resultados_tese" / "preditivo"
    alvo = Path(sys.argv[1]) if len(sys.argv) > 1 else padrao
    probs = verificar(alvo, completo="--parcial" not in sys.argv)
    print("OK: todas as conferências passaram" if not probs else "\n".join(probs))
