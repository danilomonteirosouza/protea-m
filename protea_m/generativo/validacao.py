"""Função de validação V(H, s_i, ω) ∈ {0, 1} com as condições (i)–(viii) da Metodologia.

Estrutura do roteiro (Eq. estrutura_historia_social), em JSON::

    {"titulo": str,
     "quadros": [{"texto": str, "tipo": "descritivo"|"orientacao"|"autorregulacao",
                  "cena": str, "passos": [int, ...]}, ...]}

``passos`` indica os passos de ω mostrados no quadro; é o que permite verificar a
condição (vii) quando Q_i < K (ver STATUS_GENERATIVO, "Pedidos ao contrato").

Decisões de implementação (registradas no contrato):
- (iii) limite de palavras por código de texto: 0 → 5 (narração do adulto, não impressa
  na página), 1 → 1 (palavra-chave), 2 → 5, 3 → 10.
- (iv) ações = segmentos da frase de orientação (separados por vírgula, "e", "depois"...)
  que contêm forma verbal do vocabulário controlado do idioma.
- (v) as frases de orientação são minoria: n_descritivo + n_autorregulação > n_orientação
  (o quadro de autorregulação é redigido como descrição da estratégia de calma).
- (viii) termos proibidos por restrição ativa: onomatopeias do idioma e termos dos estímulos
  auditivos do cenário (auditiva); termos visuais do idioma e do cenário (visual); termos dos
  estímulos das demais modalidades (vazios no cenário de inundação). Ocorrências negadas
  ("sem luzes piscando") não contam.
- Se (i) falha, as demais condições não são avaliadas (registradas como None).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cenario import Cenario
from .especificacao import Especificacao
from .idioma import Idioma, carregar_idioma, contar_palavras, normalizar

CONDICOES = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii")
ROTULO_CONDICAO = {
    "i": "(i) Campos obrigatórios",
    "ii": "(ii) Número de quadros",
    "iii": "(iii) Limite de palavras por quadro",
    "iv": "(iv) Ações por instrução",
    "v": "(v) Predomínio de frases descritivas",
    "vi": "(vi) Reforço de segurança e quadro de autorregulação",
    "vii": "(vii) Ordem dos passos do cenário",
    "viii": "(viii) Termos proibidos pelas restrições",
}
LIMITE_PALAVRAS = {0: 5, 1: 1, 2: 5, 3: 10}
TIPOS = ("descritivo", "orientacao", "autorregulacao")


def tipo_normalizado(tipo: Any) -> str:
    t = normalizar(str(tipo)).replace(" ", "")
    return {"descritiva": "descritivo", "orientacao": "orientacao", "autorregulacao": "autorregulacao",
            "descritivo": "descritivo"}.get(t, t)


@dataclass
class ResultadoValidacao:
    condicoes: dict[str, bool | None]
    detalhes: dict[str, list[str]] = field(default_factory=dict)

    @property
    def valido(self) -> bool:
        return all(self.condicoes.get(c) is True for c in CONDICOES)

    @property
    def violadas(self) -> list[str]:
        return [c for c in CONDICOES if self.condicoes.get(c) is False]

    def para_dict(self) -> dict:
        return {"valido": self.valido, "condicoes": self.condicoes, "violadas": self.violadas,
                "detalhes": self.detalhes}


def _campos(h: Any, K: int) -> list[str]:
    erros = []
    if not isinstance(h, dict):
        return ["a resposta não é um objeto JSON"]
    if not isinstance(h.get("titulo"), str) or not h["titulo"].strip():
        erros.append("título ausente ou vazio")
    qs = h.get("quadros")
    if not isinstance(qs, list) or not qs:
        erros.append("lista de quadros ausente ou vazia")
        return erros
    for j, q in enumerate(qs, 1):
        if not isinstance(q, dict):
            erros.append(f"quadro {j} não é objeto")
            continue
        for campo in ("texto", "cena"):
            if not isinstance(q.get(campo), str) or not q[campo].strip():
                erros.append(f"quadro {j}: campo '{campo}' ausente ou vazio")
        if tipo_normalizado(q.get("tipo", "")) not in TIPOS:
            erros.append(f"quadro {j}: tipo inválido ({q.get('tipo')!r})")
        ps = q.get("passos")
        if not isinstance(ps, list) or not all(isinstance(p, int) and not isinstance(p, bool) for p in ps):
            erros.append(f"quadro {j}: 'passos' deve ser lista de inteiros")
        elif any(not 1 <= p <= K for p in ps):
            erros.append(f"quadro {j}: passo fora de 1..{K}")
    return erros


def validar(h: Any, s: Especificacao, omega: Cenario, idioma: Idioma | None = None) -> ResultadoValidacao:
    """V(H, s, ω): 1 apenas se todas as condições (i)–(viii) forem satisfeitas."""
    lg = idioma or carregar_idioma()
    cond: dict[str, bool | None] = {c: None for c in CONDICOES}
    det: dict[str, list[str]] = {}

    erros = _campos(h, omega.K)
    cond["i"] = not erros
    if erros:
        det["i"] = erros
        return ResultadoValidacao(cond, det)

    qs = h["quadros"]
    tipos = [tipo_normalizado(q["tipo"]) for q in qs]

    # (ii) número de quadros
    cond["ii"] = len(qs) == s.hs_numero_quadros
    if not cond["ii"]:
        det["ii"] = [f"{len(qs)} quadros; especificado {s.hs_numero_quadros}"]

    # (iii) limite de palavras
    lim = LIMITE_PALAVRAS[s.hs_texto]
    exc = [f"quadro {j}: {contar_palavras(q['texto'])} palavras (limite {lim})"
           for j, q in enumerate(qs, 1) if contar_palavras(q["texto"]) > lim]
    cond["iii"] = not exc
    if exc:
        det["iii"] = exc

    # (iv) ações por instrução
    exc = []
    for j, (q, t) in enumerate(zip(qs, tipos), 1):
        if t == "orientacao":
            n = lg.contar_acoes(q["texto"])
            if n > s.hs_acoes_por_instrucao:
                exc.append(f"quadro {j}: {n} ações (máximo {s.hs_acoes_por_instrucao})")
    cond["iv"] = not exc
    if exc:
        det["iv"] = exc

    # (v) predomínio de frases não diretivas
    n_o = tipos.count("orientacao")
    n_d = tipos.count("descritivo") + tipos.count("autorregulacao")
    cond["v"] = n_d > n_o
    if not cond["v"]:
        det["v"] = [f"descritivas/autorregulação {n_d} × orientação {n_o}"]

    # (vi) reforço de segurança e quadro de autorregulação
    exc = []
    if s.hs_reforco_seguranca:
        ok = any(t == "orientacao" and lg.contem_prefixo(q["texto"], lg.dados["termos_reforco"])
                 for q, t in zip(qs, tipos))
        if not ok:
            exc.append("sem frase de orientação de reforço de segurança")
    if s.hs_quadro_autorregulacao:
        ok = any(t == "autorregulacao" and lg.contem_prefixo(q["texto"] + " " + q["cena"],
                                                             lg.dados["termos_autorregulacao"])
                 for q, t in zip(qs, tipos))
        if not ok:
            exc.append("sem quadro de autorregulação com estratégia de calma")
    cond["vi"] = not exc
    if exc:
        det["vi"] = exc

    # (vii) passos de ω na ordem definida (todos presentes, sequência não decrescente,
    # e cada passo indicado é mostrado na cena ou no texto do quadro)
    exc = []
    seq = [p for q in qs for p in q["passos"]]
    if any(b < a for a, b in zip(seq, seq[1:])):
        exc.append(f"passos fora de ordem: {seq}")
    faltam = sorted(set(range(1, omega.K + 1)) - set(seq))
    if faltam:
        exc.append(f"passos ausentes: {faltam}")
    for j, q in enumerate(qs, 1):
        for p in q["passos"]:
            marc = omega.passos[p - 1].get("marcadores", [])
            if marc and not lg.contem_prefixo(q["texto"] + " " + q["cena"], marc):
                exc.append(f"quadro {j}: passo {p} indicado, mas não mostrado na cena")
    cond["vii"] = not exc
    if exc:
        det["vii"] = exc

    # (viii) termos proibidos pelas restrições ativas
    texto_total = " ".join([h["titulo"]] + [q["texto"] + " " + q["cena"] for q in qs])
    exc = []
    for r in s.restricoes_ativas():
        termos = list(omega.termos_proibidos(r))
        if r == "hs_restricao_auditiva":
            termos += lg.dados.get("onomatopeias", [])
        if r == "hs_restricao_visual":
            termos += lg.dados.get("termos_proibidos_visual", [])
        achados = lg.encontrar(texto_total, termos)
        if achados:
            exc.append(f"{r}: {sorted(set(achados))}")
    cond["viii"] = not exc
    if exc:
        det["viii"] = exc
    return ResultadoValidacao(cond, det)
