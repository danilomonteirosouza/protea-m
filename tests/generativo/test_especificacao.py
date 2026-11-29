"""TESTE OBRIGATÓRIO (contrato, seção 3): Φ(y_verdadeiro, u, σ, A=1) reproduz as colunas hs_*."""
import csv
from pathlib import Path

import pytest

from protea_m.contratos import ABSTER, EXPLICAR
from protea_m.generativo.especificacao import COLS_HS, COLS_RESTRICOES, especificacao_para, nivel_efetivo, phi

MARSOCH = Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv"


@pytest.fixture(scope="module")
def registros():
    if not MARSOCH.exists():
        pytest.skip(f"MARSOCH não encontrada em {MARSOCH}")
    with MARSOCH.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_phi_reproduz_hs_marsoch(registros):
    assert len(registros) == 3500
    divergentes = [r["id"] for r in registros
                   if phi(int(r["nivel_matriz"]), r, EXPLICAR).vetor() != {c: int(r[c]) for c in COLS_HS}]
    assert divergentes == []


def test_phi_igual_ao_gerador_da_marsoch(registros):
    """Confere também contra a função do gerador (importada, somente leitura)."""
    import sys
    sys.path.insert(0, str(MARSOCH.parents[1]))
    try:
        import gerar_marsoch_v2 as g
    except Exception as e:  # pragma: no cover
        pytest.skip(f"gerador indisponível: {e}")
    for r in registros[::7]:
        reg = {k: int(r[k]) for k in ("compreensao_linguagem_verbal", "meio_com_oralidade", "manipulacao_objetos",
                                      "usa_oralidade")}
        reg["nivel"] = int(r["nivel_matriz"])
        sens = {c: int(r[c]) for c in g.COLS_QUAD + g.COLS_MOD}
        esperado = {c: v for c, v in g.especificacao_hs(reg, sens).items() if c in COLS_HS}
        assert phi(reg["nivel"], r).vetor() == esperado


def test_nivel_efetivo():
    assert [nivel_efetivo(y, EXPLICAR) for y in range(1, 8)] == list(range(1, 8))
    assert [nivel_efetivo(y, ABSTER) for y in range(1, 8)] == [1, 1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        nivel_efetivo(8, EXPLICAR)
    with pytest.raises(ValueError):
        nivel_efetivo(3, "OUTRA")


def test_formato_conservador(registros):
    for r in registros[:200]:
        y = int(r["nivel_matriz"])
        s = especificacao_para(y, ABSTER, r)
        base = phi(max(1, y - 1), r, EXPLICAR)
        assert s.conservador and s.nivel_efetivo == max(1, y - 1)
        assert all(getattr(s, c) == 1 for c in COLS_RESTRICOES)
        assert s.hs_reforco_seguranca == 1 and s.hs_quadro_autorregulacao == 1
        assert s.hs_mediacao_adulto == 0
        for c in ("hs_representacao_visual", "hs_texto", "hs_acoes_por_instrucao", "hs_numero_quadros"):
            assert getattr(s, c) == getattr(base, c)
