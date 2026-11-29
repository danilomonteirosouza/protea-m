"""Testes dos scripts clínicos com dados FICTÍCIOS (nunca vão para a tese)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from protea_m.clinico import estatistica as st
from protea_m.clinico.analise import analisar
from protea_m.clinico.ficticio import gerar
from protea_m.clinico.formularios import FORMULARIOS, escrever_modelos
from protea_m.clinico.saida import Saida, fmt

MARSOCH = Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv"


def test_kappa_ponderado_casos_conhecidos():
    a = [1, 2, 3, 4, 5, 6, 7]
    assert st.kappa_ponderado(a, a) == pytest.approx(1.0)
    # valor de referência calculado à mão: concordância invertida perfeita → κw = −1
    assert st.kappa_ponderado(a, a[::-1]) == pytest.approx(-1.0)
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(0)
    x = rng.integers(1, 8, 200)
    y = np.clip(x + rng.integers(-1, 2, 200), 1, 7)
    assert st.kappa_ponderado(x, y) == pytest.approx(cohen_kappa_score(x, y, weights="quadratic", labels=range(1, 8)))


def test_regra_h1():
    assert st.regra_h1(0.65, 0.80) == "aceita"
    assert st.regra_h1(0.40, 0.60) == "rejeitada"
    assert st.regra_h1(0.50, 0.70) == "inconclusiva"


def test_ivc_e_kappa_modificado():
    # Polit, Beck e Owen (2007): 3 especialistas, I-CVI = 1,00 → κ* = 1,00; 6 de 9 (0,67) → p_c = 0,164 e κ* = 0,60
    assert st.ivc_item([3, 4, 4]) == 1.0
    assert st.kappa_modificado(1.0, 3) == pytest.approx(1.0)
    assert st.kappa_modificado(6 / 9, 9) == pytest.approx(0.60, abs=0.01)


def test_nap_pnd_tau_u():
    A, B = [10, 20, 15], [60, 70, 80, 50]
    assert st.nap(A, B) == 1.0
    assert st.pnd(A, B) == 100.0
    r = st.tau_u(A, B)
    assert r["tau_u"] == pytest.approx(1.0) and not r["corrigido"]
    # linha de base com tendência crescente significativa → correção aplicada
    r = st.tau_u([0, 10, 20, 30, 40, 50, 60], [70, 80, 90])
    assert r["corrigido"] and r["tau_u"] < 1.0


def test_ece_e_brier():
    f = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.array([1, 1, 0, 0])
    assert st.brier_binario(f, y) == pytest.approx(np.mean((f - y) ** 2))
    assert 0 <= st.ece_binario(f, y) <= 1


def test_formularios(tmp_path):
    arquivos = escrever_modelos(tmp_path)
    assert len(arquivos) == len(FORMULARIOS) + 1
    cab = (tmp_path / "coleta_etapa1a.csv").read_text(encoding="utf-8").strip().split(",")
    assert len([c for c in cab if c not in {"codigo_crianca", "especialista", "data_avaliacao", "nivel_atribuido",
                                            "pessoa_referencia", "objeto_conforto", "experiencias_anteriores",
                                            "medos_especificos", "limitacoes_mobilidade", "observacoes"}]) == 83


def test_fmt():
    assert fmt(0.6123, 2) == "0,61"
    assert fmt(0.5, 1, pct=True) == "50,0"
    assert fmt(float("nan")) == "---"


def test_analise_completa_ficticia(tmp_path):
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    dados = gerar(tmp_path / "dados", MARSOCH)
    saida = tmp_path / "saida"
    p = analisar(dados, saida, MARSOCH)
    v = json.loads(p.read_text(encoding="utf-8"))
    assert v["ficticio"] is True
    assert (saida / "FICTICIO.txt").exists()
    for t in ("tab_etapa1a", "tab_etapa1a_tempo", "tab_etapa1b", "tab_etapa1c", "tab_etapa1d", "tab_etapa2",
              "tab_etapa2_secundarios", "tab_validade_social", "tab_participantes"):
        assert (saida / "tabelas" / f"{t}.tex").exists(), t
    assert (saida / "figuras" / "confusao_clinica.pdf").exists()
    assert (saida / "figuras" / "linhas_base.pdf").exists()
    assert (saida / "figuras" / "confiabilidade_clinica.pdf").exists()
    assert (saida / "etapa2_dces.R").exists() and (saida / "etapa2_scdhlm.csv").exists()
    assert v["valores"]["etapa1b_h2"]["texto"] in ("aceita", "não aceita")
    assert "\\midrule \\\\" not in (saida / "tabelas" / "tab_etapa1a.tex").read_text(encoding="utf-8")
    n_col = {"tab_etapa1a": 4, "tab_etapa1b": 2, "tab_etapa1d": 4, "tab_etapa2_secundarios": 8, "tab_etapa1a_tempo": 2}
    for t, k in n_col.items():
        for l in (saida / "tabelas" / f"{t}.tex").read_text(encoding="utf-8").splitlines():
            if l.endswith("\\\\") and "multicolumn" not in l:
                assert l.count(" & ") == k - 1, (t, l)
    assert v["valores"]["etapa1a_h1"]["texto"] in ("aceita", "rejeitada", "inconclusiva")
    assert -1 <= v["valores"]["etapa1a_kappa_sistema"]["valor"] <= 1
    assert not math.isnan(v["resultados"]["etapa2"]["d_ces"]["bc_smd"])


def test_ficticio_nao_vai_para_resultados_tese(tmp_path):
    with pytest.raises(RuntimeError):
        Saida(tmp_path / "resultados_tese" / "clinico", ficticio=True)


def test_regra_proc_reproduz_marsoch():
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    import pandas as pd

    from protea_m.clinico.preparo import pontuar_proc
    d = pd.read_csv(MARSOCH).head(300)
    assert all(pontuar_proc(r) == r["proc_total"] for r in d.to_dict("records"))


def test_preparo_etapa1d_e_explicacoes(tmp_path):
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    import pandas as pd

    from protea_m.clinico.preparo import amostra_etapa1d, sortear_explicacoes
    a = pd.read_csv(amostra_etapa1d(tmp_path / "a.csv", 2, marsoch=MARSOCH))
    assert len(a) == 14 and "Nível da Matriz" not in a.columns and not any(c.startswith("HS:") for c in a.columns)
    dados = gerar(tmp_path / "d", MARSOCH)
    ch = pd.read_csv(sortear_explicacoes(dados / "predicoes_protea.csv", tmp_path / "k.csv"))
    assert set(ch.origem) == {"liberada", "controle"}
    assert (ch.groupby("codigo_crianca").explicacao.apply(sorted).apply(tuple) == ("A", "B")).all()
