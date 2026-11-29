"""Cada condição (i)–(viii) de V é exercitada isoladamente a partir de um roteiro válido."""
import csv
from copy import deepcopy as clonar
from pathlib import Path

import pytest

from protea_m.contratos import ABSTER, EXPLICAR
from protea_m.generativo.contingencia import roteiro_contingencia
from protea_m.generativo.especificacao import especificacao_para
from protea_m.generativo.validacao import CONDICOES, validar

MARSOCH = Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv"


def _base(s, omega):
    h = roteiro_contingencia(s, omega)
    assert validar(h, s, omega).valido
    return h


def test_contingencia_valida_em_toda_a_marsoch(omega):
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    with MARSOCH.open(encoding="utf-8") as f:
        regs = list(csv.DictReader(f))
    specs = {especificacao_para(y, d, r) for r in regs for d in (EXPLICAR, ABSTER) for y in range(1, 8)}
    assert len(specs) > 100
    for s in specs:
        h = roteiro_contingencia(s, omega)
        assert validar(h, s, omega).valido, s


def test_i_campos(s_simples, omega):
    h = _base(s_simples, omega)
    for mut in (lambda x: x.pop("titulo"), lambda x: x["quadros"][0].pop("cena"),
                lambda x: x["quadros"][1].update(tipo="pergunta"), lambda x: x["quadros"][0].update(passos="1"),
                lambda x: x["quadros"][0].update(passos=[9])):
        g = clonar(h)
        mut(g)
        r = validar(g, s_simples, omega)
        assert r.condicoes["i"] is False and not r.valido
        assert all(r.condicoes[c] is None for c in CONDICOES[1:])
    assert validar("texto solto", s_simples, omega).condicoes["i"] is False


def test_ii_numero_de_quadros(s_simples, omega):
    g = clonar(_base(s_simples, omega))
    g["quadros"].insert(0, dict(g["quadros"][0], passos=[1]))
    assert validar(g, s_simples, omega).violadas == ["ii"]


def test_iii_limite_de_palavras(s_simples, omega):
    g = clonar(_base(s_simples, omega))
    g["quadros"][0]["texto"] = "Alerta forte"  # palavra-chave única (hs_texto = 1)
    assert s_simples.hs_texto == 1
    assert validar(g, s_simples, omega).violadas == ["iii"]


def test_iv_acoes_por_instrucao(reg, omega):
    s = especificacao_para(4, EXPLICAR, reg)  # narração <= 5 palavras, 1 ação
    g = clonar(_base(s, omega))
    j = next(i for i, q in enumerate(g["quadros"]) if q["tipo"] == "orientacao")
    g["quadros"][j]["texto"] = "Pegue mochila, fique perto."
    r = validar(g, s, omega)
    assert r.violadas == ["iv"], r.para_dict()


def test_v_predominio_descritivo(s_simples, omega):
    g = clonar(_base(s_simples, omega))
    for q in g["quadros"][:2]:
        q["tipo"] = "orientacao"
        q["texto"] = "Perto"
    r = validar(g, s_simples, omega)
    assert "v" in r.violadas and set(r.violadas) <= {"v"}


def test_vi_reforco_e_autorregulacao(s_conservador, omega):
    g = clonar(_base(s_conservador, omega))
    j = next(i for i, q in enumerate(g["quadros"]) if q["tipo"] == "autorregulacao")
    g["quadros"][j]["tipo"] = "descritivo"
    assert validar(g, s_conservador, omega).violadas == ["vi"]
    g = clonar(_base(s_conservador, omega))
    j = next(i for i, q in enumerate(g["quadros"]) if q["tipo"] == "orientacao")
    g["quadros"][j]["texto"] = "Eu pego a mochila."
    assert validar(g, s_conservador, omega).violadas == ["vi"]


def test_vii_ordem_dos_passos(s_simples, omega):
    h = _base(s_simples, omega)
    g = clonar(h)
    g["quadros"][0]["passos"], g["quadros"][1]["passos"] = g["quadros"][1]["passos"], g["quadros"][0]["passos"]
    g["quadros"][0]["cena"], g["quadros"][1]["cena"] = g["quadros"][1]["cena"], g["quadros"][0]["cena"]
    assert "vii" in validar(g, s_simples, omega).violadas
    g = clonar(h)
    g["quadros"][-1]["passos"] = g["quadros"][-1]["passos"][:-1]  # passo ausente
    assert validar(g, s_simples, omega).violadas == ["vii"]
    g = clonar(h)
    g["quadros"][0]["cena"] = "uma sala vazia"  # passo indicado e não mostrado
    assert validar(g, s_simples, omega).violadas == ["vii"]


def test_viii_termos_proibidos(s_conservador, s_simples, omega):
    g = clonar(_base(s_conservador, omega))
    g["quadros"][0]["cena"] += "; a sirene faz uiuiu"
    assert validar(g, s_conservador, omega).violadas == ["viii"]
    g = clonar(_base(s_conservador, omega))
    g["quadros"][0]["cena"] += "; luzes piscando no carro"
    assert validar(g, s_conservador, omega).violadas == ["viii"]
    g = clonar(_base(s_conservador, omega))
    g["quadros"][0]["cena"] += "; sem luzes piscando"  # negação não conta
    assert validar(g, s_conservador, omega).valido
    # sem restrições ativas, a onomatopeia não é proibida
    g = clonar(_base(s_simples, omega))
    g["quadros"][0]["cena"] += "; a sirene faz uiuiu"
    assert s_simples.restricoes_ativas() == []
    assert validar(g, s_simples, omega).valido


def test_contagem_de_acoes(lg):
    assert lg.contar_acoes("Eu fico perto do adulto, longe da água.") == 1
    assert lg.contar_acoes("Pare de brincar e vá até a mamãe.") == 2
    assert lg.contar_acoes("Pegue a mochila, segure a mão e fique no ponto seguro.") == 3
    assert lg.contar_acoes("Fique perto do papai e da mamãe.") == 1
