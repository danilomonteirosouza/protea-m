"""Roteiro de contingência H^mod(s_i, ω, ℓ), montado deterministicamente (Eq. selecao_roteiro).

Distribuição dos quadros (Q = hs_numero_quadros):
- último quadro: autorregulação (passo 6), se o indicador estiver ativo;
- penúltimo (ou último): uma frase de orientação (passo 5, e 6 quando não há autorregulação),
  que é também o reforço de segurança;
- demais quadros: frases descritivas, com os passos 1–4 divididos em blocos contíguos.
Assim n_descritivo + n_autorregulação ≥ 2 > 1 = n_orientação para todo Q ≥ 3, e a frase de
orientação tem uma única ação. O resultado é verificado por V antes de ser devolvido.
"""
from __future__ import annotations

from .cenario import MODALIDADE_RESTRICAO, Cenario
from .especificacao import Especificacao
from .idioma import Idioma, carregar_idioma
from .validacao import validar

CHAVE_TEXTO = {0: "narracao", 1: "palavra", 2: "curta", 3: "simples"}


def _blocos(itens: list[int], n: int) -> list[list[int]]:
    base, resto = divmod(len(itens), n)
    out, i = [], 0
    for b in range(n):
        tam = base + (1 if b < resto else 0)
        out.append(itens[i:i + tam])
        i += tam
    return out


def _cena(omega: Cenario, passos: list[int], s: Especificacao, extra: str = "") -> str:
    partes = [extra] if extra else []
    partes += [omega.preencher(omega.passos[p - 1]["cena"]) for p in passos]
    ativos = set(s.restricoes_ativas())
    for e in omega.estimulos:
        if MODALIDADE_RESTRICAO.get(e["modalidade"]) in ativos and e.get("passo") in passos and e.get("cena_antecipacao"):
            partes.append(omega.preencher(e["cena_antecipacao"]))
    return "; ".join(partes)


def plano_quadros(s: Especificacao, K: int) -> list[dict]:
    """Tipo e passos de cada quadro (usado por H^mod e, como plano sugerido, pela instrução Γ)."""
    Q = s.hs_numero_quadros
    autorreg = bool(s.hs_quadro_autorregulacao)
    plano = [{"tipo": "descritivo", "passos": b} for b in _blocos(list(range(1, K - 1)), Q - 1 - int(autorreg))]
    plano.append({"tipo": "orientacao", "passos": [K - 1] if autorreg else [K - 1, K]})
    if autorreg:
        plano.append({"tipo": "autorregulacao", "passos": [K]})
    return plano


def _montar(s: Especificacao, omega: Cenario) -> dict:
    chave = CHAVE_TEXTO[s.hs_texto]
    quadros = []
    for p in plano_quadros(s, omega.K):
        if p["tipo"] == "descritivo":
            texto, cena = omega.passos[p["passos"][0] - 1]["frase"][chave], _cena(omega, p["passos"], s)
        else:
            bloco = omega.orientacao if p["tipo"] == "orientacao" else omega.autorregulacao
            texto = bloco["frase"][chave]
            cena = _cena(omega, p["passos"], s, omega.preencher(bloco["cena"]))
        quadros.append({"texto": texto, "tipo": p["tipo"], "cena": cena, "passos": list(p["passos"])})
    return {"titulo": omega.titulo_modelo, "quadros": quadros}


def roteiro_contingencia(s: Especificacao, omega: Cenario, idioma: Idioma | None = None) -> dict:
    """H^mod: satisfaz V por construção (verificado; z da criança é descartado se o violar)."""
    lg = idioma or carregar_idioma()
    h = _montar(s, omega)
    if validar(h, s, omega, lg).valido:
        return h
    padrao = omega.com_z(None)
    padrao.z = dict(_z_padrao(omega))
    h = _montar(s, padrao)
    res = validar(h, s, padrao, lg)
    if not res.valido:  # não deve ocorrer: erro de configuração do cenário
        raise RuntimeError(f"roteiro de contingência inválido: {res.para_dict()}")
    return h


def _z_padrao(omega: Cenario) -> dict:
    from .cenario import carregar_cenario
    try:
        return carregar_cenario(omega.origem or omega.id).z
    except Exception:  # pragma: no cover
        return {}
