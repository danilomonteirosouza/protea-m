"""Nível efetivo (Eq. nivel_efetivo) e especificação de formato Φ (Eq. especificacao_hs).

Φ aplica as mesmas regras das colunas ``hs_*`` da MARSOCH v2.2.1
(``dados/marsoch/gerar_marsoch_v2.py::especificacao_hs``), agora a partir do nível
efetivo ỹ. Com A = 1 (EXPLICAR) e o nível verdadeiro, Φ reproduz exatamente as 12
colunas ``hs_*`` da base (teste em ``tests/generativo/test_especificacao.py``).

No formato conservador (A = 0, ABSTER): especificação do nível ỹ = max(1, ŷ − 1),
todos os indicadores de restrição sensorial, o reforço de segurança e o quadro de
autorregulação ativados e mediação do adulto 0 (condução integral).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from ..contratos import ABSTER, EXPLICAR

# Variáveis observadas u_i (PROC) e perfil sensorial σ_i (Dunn), nomes do codebook.
COLS_U = ("compreensao_linguagem_verbal", "meio_com_oralidade", "manipulacao_objetos")
COLS_QUADRANTES = ("sens_registro_baixo", "sens_busca_sensorial", "sens_sensibilidade", "sens_evitacao")
COLS_MODALIDADES = ("reat_auditiva", "reat_visual", "reat_tatil", "reat_vestibular", "reat_oral")
COLS_SIGMA = COLS_QUADRANTES + COLS_MODALIDADES

COLS_HS = (
    "hs_representacao_visual", "hs_texto", "hs_acoes_por_instrucao", "hs_numero_quadros",
    "hs_mediacao_adulto", "hs_restricao_auditiva", "hs_restricao_visual", "hs_restricao_tatil",
    "hs_restricao_vestibular", "hs_restricao_oral", "hs_reforco_seguranca", "hs_quadro_autorregulacao",
)
COLS_RESTRICOES = ("hs_restricao_auditiva", "hs_restricao_visual", "hs_restricao_tatil",
                   "hs_restricao_vestibular", "hs_restricao_oral")

IDX_FRASES = 4          # meio_com_oralidade >= 4: "frases telegráficas com 3 ou mais palavras"
MANIP_ATENCAO_CURTA = (1, 4)  # desiste no obstáculo / tempo de atenção curto
HIPER, HIPO = 2, 0      # reatividade: 0 hipo, 1 típico, 2 hiper
DEFINIDA = 2            # quadrante de Dunn: 2 = diferença definitiva

# Textos dos códigos (idênticos ao codebook da MARSOCH v2.2.1)
REPRESENTACAO = (
    "fotografias reais do próprio ambiente da criança + objeto de referência concreto apresentado junto",
    "fotografias reais com gesto convencional modelado (apontar, acenar, balançar a cabeça)",
    "fotografias ou desenhos realistas (símbolos concretos: parecem com o que representam)",
    "pictogramas (símbolos abstratos) acompanhados da palavra escrita",
    "ilustrações com frases curtas (linguagem: combinação de símbolos)",
)
TEXTO = (
    "sem texto na página: o adulto narra",
    "uma palavra-chave por quadro",
    "frase curta por quadro (até 5 palavras)",
    "frases simples por quadro (até 10 palavras)",
)
MEDIACAO = (
    "adulto lê, modela e conduz fisicamente cada passo",
    "adulto lê e aponta cada quadro; criança observa e imita",
    "leitura compartilhada: criança acompanha e responde",
)
NOME_RESTRICAO = {
    "hs_restricao_auditiva": "auditiva",
    "hs_restricao_visual": "visual",
    "hs_restricao_tatil": "tátil",
    "hs_restricao_vestibular": "vestibular",
    "hs_restricao_oral": "oral/olfativa",
    "hs_reforco_seguranca": "reforço de segurança",
    "hs_quadro_autorregulacao": "quadro de autorregulação",
}


def nivel_efetivo(nivel_previsto: int, decisao: str) -> int:
    """ỹ = ŷ se EXPLICAR; max(1, ŷ − 1) se ABSTER."""
    if decisao not in (EXPLICAR, ABSTER):
        raise ValueError(f"decisão inválida: {decisao}")
    y = int(nivel_previsto)
    if not 1 <= y <= 7:
        raise ValueError(f"nível fora de 1..7: {y}")
    return y if decisao == EXPLICAR else max(1, y - 1)


@dataclass(frozen=True)
class Especificacao:
    """Vetor s_i: cinco componentes de formato e sete indicadores."""

    hs_representacao_visual: int
    hs_texto: int
    hs_acoes_por_instrucao: int
    hs_numero_quadros: int
    hs_mediacao_adulto: int
    hs_restricao_auditiva: int
    hs_restricao_visual: int
    hs_restricao_tatil: int
    hs_restricao_vestibular: int
    hs_restricao_oral: int
    hs_reforco_seguranca: int
    hs_quadro_autorregulacao: int
    nivel_efetivo: int
    conservador: bool

    def vetor(self) -> dict[str, int]:
        return {c: int(getattr(self, c)) for c in COLS_HS}

    def para_dict(self) -> dict[str, Any]:
        return asdict(self)

    def restricoes_ativas(self) -> list[str]:
        return [c for c in COLS_RESTRICOES if getattr(self, c)]

    def descricao(self) -> dict[str, Any]:
        """Decodificação textual (rótulos do codebook)."""
        n = self.hs_acoes_por_instrucao
        return {
            "representacao_visual": REPRESENTACAO[self.hs_representacao_visual],
            "texto": TEXTO[self.hs_texto],
            "acoes_por_instrucao": f"{n} ação por instrução" if n == 1 else f"até {n} ações por instrução",
            "numero_quadros": f"{self.hs_numero_quadros} quadros",
            "mediacao_adulto": MEDIACAO[self.hs_mediacao_adulto],
            "restricoes_ativas": [NOME_RESTRICAO[c] for c in self.restricoes_ativas()],
            "reforco_seguranca": bool(self.hs_reforco_seguranca),
            "quadro_autorregulacao": bool(self.hs_quadro_autorregulacao),
            "nivel_efetivo": self.nivel_efetivo,
            "formato": "conservador" if self.conservador else "padrão",
        }

    @classmethod
    def de_dict(cls, d: Mapping[str, Any]) -> "Especificacao":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _int(reg: Mapping[str, Any], col: str) -> int:
    if col not in reg:
        raise KeyError(f"coluna obrigatória ausente no registro: {col}")
    return int(float(reg[col]))


def phi(nivel: int, registro: Mapping[str, Any], decisao: str = EXPLICAR) -> Especificacao:
    """s_i = Φ(ỹ_i, u_i, σ_i, A_i).

    ``nivel`` é o nível efetivo ỹ (já rebaixado quando A = 0; use
    :func:`especificacao_para` para partir de ŷ). ``registro`` traz u_i e σ_i
    com os nomes de colunas do codebook.
    """
    nv = int(nivel)
    if not 1 <= nv <= 7:
        raise ValueError(f"nível fora de 1..7: {nv}")
    comp5 = _int(registro, "compreensao_linguagem_verbal")
    oral = _int(registro, "meio_com_oralidade")
    manip = _int(registro, "manipulacao_objetos")
    s = {c: _int(registro, c) for c in COLS_SIGMA}

    rep = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 3, 7: 4}[nv]
    if nv <= 4:
        txt = 0
    elif nv <= 6:
        txt = 1
    else:
        txt = 3 if (oral >= IDX_FRASES and comp5 >= 3) else 2
    acoes = {0: 1, 1: 1, 2: 2, 3: 3, 4: 3}[comp5]
    quadros = 3 if nv <= 2 else (4 if nv <= 5 else 5)
    if manip in MANIP_ATENCAO_CURTA:
        quadros = max(3, quadros - 1)
    mediacao = 0 if nv <= 3 else (1 if nv <= 5 else 2)

    hiper_def = max(s["sens_sensibilidade"], s["sens_evitacao"]) == DEFINIDA
    r_aud = int(s["reat_auditiva"] == HIPER or hiper_def)
    r_vis = int(s["reat_visual"] == HIPER)
    r_tat = int(s["reat_tatil"] == HIPER)
    r_ves = int(s["reat_vestibular"] == HIPER)
    r_ora = int(s["reat_oral"] == HIPER)
    n_hipo = sum(s[m] == HIPO for m in COLS_MODALIDADES)
    reforco = int(s["sens_busca_sensorial"] >= 1 or s["sens_registro_baixo"] == DEFINIDA or n_hipo >= 2)
    autorreg = int(s["sens_evitacao"] >= 1 or s["sens_sensibilidade"] == DEFINIDA)

    conservador = decisao == ABSTER
    if conservador:
        r_aud = r_vis = r_tat = r_ves = r_ora = 1
        reforco = autorreg = 1
        mediacao = 0
    return Especificacao(rep, txt, acoes, quadros, mediacao, r_aud, r_vis, r_tat, r_ves, r_ora,
                         reforco, autorreg, nv, conservador)


def especificacao_para(nivel_previsto: int, decisao: str, registro: Mapping[str, Any]) -> Especificacao:
    """Atalho: ỹ pela Eq. nivel_efetivo e s_i = Φ(ỹ, u, σ, A)."""
    return phi(nivel_efetivo(nivel_previsto, decisao), registro, decisao)
