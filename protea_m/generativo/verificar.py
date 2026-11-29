"""Conferência automática das saídas exigidas na seção 4.2 do contrato (módulo generativo)."""
from __future__ import annotations

import json
from pathlib import Path

TABELAS = ["tab_resultados_generativo", "tab_resultados_generativo_cabecalho", "tab_violacoes_validacao"]
FIGURAS = ["hs_presimbolica", "hs_simbolica", "hs_conservadora"]
ARQUIVOS_EXEMPLO = ["pagina.png", "roteiro.json", "especificacao.json", "kappa.json"]
CHAVES = ["gen_R", "gen_semente_amostra", "gen_semente_geracao", "gen_n_historias", "gen_pct_valido_primeira",
          "gen_pct_contingencia", "gen_tempo_roteiro_s", "gen_tempo_pagina_s"]


def verificar(out: str | Path) -> list[str]:
    out = Path(out)
    problemas = []
    for t in TABELAS:
        if not (out / "tabelas" / f"{t}.tex").exists():
            problemas.append(f"falta tabelas/{t}.tex")
    for f in FIGURAS:
        if not (out / "figuras" / f"{f}.png").exists():
            problemas.append(f"falta figuras/{f}.png")
        for a in ARQUIVOS_EXEMPLO:
            if not (out / "exemplos" / f / a).exists():
                problemas.append(f"falta exemplos/{f}/{a}")
    for a in ("valores.json", "manifesto.json", "historias.csv"):
        if not (out / a).exists():
            problemas.append(f"falta {a}")
    if (out / "valores.json").exists():
        v = json.loads((out / "valores.json").read_text(encoding="utf-8")).get("valores", {})
        for c in CHAVES:
            if c not in v:
                problemas.append(f"valores.json sem {c}")
        for k, d in v.items():
            if not isinstance(d, dict) or "texto" not in d:
                problemas.append(f"valores.json: chave malformada {k}")
    tab = out / "tabelas" / "tab_resultados_generativo.tex"
    if tab.exists():
        linhas = [l for l in tab.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(linhas) != 8:
            problemas.append(f"tab_resultados_generativo com {len(linhas)} linhas (esperado 8)")
    if (out / "manifesto.json").exists():
        texto = (out / "manifesto.json").read_text(encoding="utf-8")
        if any(p in texto for p in ("sk-", "sk-ant-", "olp_", "hf_")):
            problemas.append("manifesto.json contém algo com formato de chave de API")
    return problemas
