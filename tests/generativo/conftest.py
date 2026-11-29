import pytest

from protea_m.contratos import ABSTER, EXPLICAR
from protea_m.generativo.cenario import carregar_cenario
from protea_m.generativo.especificacao import especificacao_para
from protea_m.generativo.idioma import carregar_idioma

# Registro fictício mínimo (u_i e σ_i), sem relação com pessoas reais.
REG_BASE = {
    "compreensao_linguagem_verbal": 1, "meio_com_oralidade": 0, "manipulacao_objetos": 3,
    "sens_registro_baixo": 0, "sens_busca_sensorial": 0, "sens_sensibilidade": 0, "sens_evitacao": 0,
    "reat_auditiva": 1, "reat_visual": 1, "reat_tatil": 1, "reat_vestibular": 1, "reat_oral": 1,
}


@pytest.fixture
def omega():
    return carregar_cenario("inundacao")


@pytest.fixture
def lg():
    return carregar_idioma("pt-BR")


@pytest.fixture
def reg():
    return dict(REG_BASE)


@pytest.fixture
def s_simples(reg):
    """Nível 5, EXPLICAR, sem indicadores: 4 quadros, 1 palavra-chave, 1 ação."""
    return especificacao_para(5, EXPLICAR, reg)


@pytest.fixture
def s_conservador(reg):
    return especificacao_para(3, ABSTER, reg)


