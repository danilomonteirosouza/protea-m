"""Instrução do roteiro c_i = Γ(s_i, ω, ℓ) (Eq. prompt_roteiro) e esquema da resposta.

A instrução é construída deterministicamente: regras de Gray, componentes de formato de s_i,
instruções das restrições ativas aplicadas aos estímulos de ω, passos de ω, campos z e o
esquema JSON da resposta.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .cenario import Cenario
from .contingencia import plano_quadros
from .especificacao import Especificacao
from .idioma import Idioma, carregar_idioma
from .validacao import LIMITE_PALAVRAS

VERSAO_GAMMA = "1.1"


def esquema_roteiro(K: int, Q: int | None = None) -> dict:
    """Esquema JSON de H_i = (τ_i, (q_i1..q_iQ)), q = (texto, tipo, cena, passos)."""
    quadro = {
        "type": "object",
        "properties": {
            "texto": {"type": "string"},
            "tipo": {"type": "string", "enum": ["descritivo", "orientacao", "autorregulacao"]},
            "cena": {"type": "string"},
            "passos": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": K}},
        },
        "required": ["texto", "tipo", "cena", "passos"],
        "additionalProperties": False,
    }
    lista = {"type": "array", "items": quadro}
    if Q:
        lista["minItems"] = Q
        lista["maxItems"] = Q
    return {
        "type": "object",
        "properties": {"titulo": {"type": "string"}, "quadros": lista},
        "required": ["titulo", "quadros"],
        "additionalProperties": False,
    }


@dataclass
class Instrucao:
    sistema: str
    usuario: str
    esquema: dict

    def hash(self) -> str:
        bruto = json.dumps([self.sistema, self.usuario, self.esquema], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(bruto.encode("utf-8")).hexdigest()[:12]

    def para_dict(self) -> dict:
        return {"sistema": self.sistema, "usuario": self.usuario, "esquema": self.esquema, "hash": self.hash()}


def _texto_regra(s: Especificacao) -> str:
    lim = LIMITE_PALAVRAS[s.hs_texto]
    if s.hs_texto == 0:
        return (f"a página não tem texto; o campo 'texto' é a frase que o adulto narra em voz alta, "
                f"com no máximo {lim} palavras")
    if s.hs_texto == 1:
        return "o campo 'texto' tem exatamente UMA palavra-chave (sem artigo)"
    return f"o campo 'texto' tem no máximo {lim} palavras"


def gamma(s: Especificacao, omega: Cenario, idioma: Idioma | None = None) -> Instrucao:
    """c_i = Γ(s_i, ω, ℓ)."""
    lg = idioma or carregar_idioma()
    d = s.descricao()
    Q, K, N = s.hs_numero_quadros, omega.K, s.hs_acoes_por_instrucao
    linhas = []
    linhas.append(f"Escreva uma História Social em {lg.dados['nome']} sobre o tema: {omega.tema} "
                  f"(cenário: {omega.nome}).")
    linhas.append("\nRegras de Carol Gray que a história deve seguir:")
    linhas += [f"- {r}" for r in lg.dados["regras_gray"]]
    linhas.append("\nFormato definido para esta criança:")
    linhas.append(f"- representação visual: {d['representacao_visual']}")
    linhas.append(f"- texto: {d['texto']}; {_texto_regra(s)}")
    linhas.append(f"- exatamente {Q} quadros")
    linhas.append(f"- cada frase de orientação tem no máximo {N} {'ação' if N == 1 else 'ações'} "
                  f"(um verbo de ação por ação)")
    linhas.append(f"- mediação do adulto: {d['mediacao_adulto']}")
    linhas.append("\nTipos de frase (campo 'tipo'):")
    for t in lg.dados["tipos"]:
        linhas.append(f"- {t}: {lg.dados['rotulo_tipo'][t]}")
    linhas.append("- a soma dos quadros 'descritivo' e 'autorregulacao' deve ser MAIOR que o número de quadros "
                  "'orientacao'")
    ativos = s.restricoes_ativas()
    extras = [c for c in ("hs_reforco_seguranca", "hs_quadro_autorregulacao") if getattr(s, c)]
    if ativos or extras:
        linhas.append("\nAdaptações obrigatórias:")
        for c in ativos:
            linhas.append(f"- {lg.dados['instrucoes_restricao'][c]}")
            for e in omega.estimulos_restritos([c]):
                linhas.append(f"  - estímulo do cenário: {e['descricao']}: {e['alternativa']}")
        if s.hs_reforco_seguranca:
            linhas.append(f"- {lg.dados['instrucoes_restricao']['hs_reforco_seguranca']}; use um quadro do tipo "
                          f"'orientacao' com a palavra 'perto', 'junto', 'mão' ou 'longe'")
        if s.hs_quadro_autorregulacao:
            linhas.append(f"- {lg.dados['instrucoes_restricao']['hs_quadro_autorregulacao']}; use um quadro do "
                          f"tipo 'autorregulacao', redigido como descrição da estratégia de calma")
    if "hs_restricao_auditiva" in ativos:
        linhas.append("- não escreva nenhuma onomatopeia (por exemplo, sons de sirene, de chuva ou de água)")
    if "hs_restricao_visual" in ativos:
        linhas.append("- não descreva luzes que piscam, relâmpagos, clarões nem cores fortes nas cenas")
    linhas.append(f"\nPassos do cenário, na ordem (todos os {K} devem aparecer, distribuídos nos {Q} quadros, "
                  f"sem voltar a um passo anterior):")
    for p in omega.passos:
        linhas.append(f"{p['id']}. {p['comportamento']}")
    linhas.append("No campo 'passos' de cada quadro, liste os números dos passos que o quadro mostra; a 'cena' "
                  "deve mostrar cada um desses passos explicitamente.")
    lim = LIMITE_PALAVRAS[s.hs_texto]
    limite = "exatamente 1 palavra (sem artigo)" if s.hs_texto == 1 else f"uma única frase de no máximo {lim} palavras"
    linhas.append(f"\nPlano dos {Q} quadros (siga exatamente o tipo e os passos de cada quadro):")
    for j, p in enumerate(plano_quadros(s, K), 1):
        desc = "; ".join(omega.passos[k - 1]["comportamento"].rstrip(".").lower() for k in p["passos"])
        chaves = ", ".join(omega.passos[k - 1]["marcadores"][0].replace("mao", "mão").replace("agua", "água")
                           for k in p["passos"])
        nota = ""
        if p["tipo"] == "orientacao":
            nota = (f"; frase de orientação literal e positiva, com no máximo {N} {'ação' if N == 1 else 'ações'}"
                    + (", com a palavra 'perto', 'junto', 'mão' ou 'longe'" if s.hs_reforco_seguranca else ""))
        if p["tipo"] == "autorregulacao":
            nota = "; estratégia de calma (respirar devagar, abraçar o objeto de conforto, abafador)"
        linhas.append(f"- quadro {j}: tipo '{p['tipo']}', passos {p['passos']} ({desc}); texto: {limite}{nota}; "
                      f"a cena deve citar: {chaves}")
    z = {k: v for k, v in omega.z.items() if v}
    if z:
        linhas.append("\nInformações da criança para esta situação:")
        nomes = {"pessoa_referencia": "pessoa que estará com a criança", "objeto_conforto": "objeto de conforto",
                 "experiencias_anteriores": "experiências anteriores semelhantes",
                 "medos_especificos": "medos específicos", "limitacoes_mobilidade": "limitações de mobilidade"}
        for k, v in z.items():
            linhas.append(f"- {nomes.get(k, k)}: {v}")
    linhas.append("\nCampo 'cena': descrição visual do quadro para o ilustrador (o que aparece, onde e quem), "
                  "em uma ou duas frases, sem texto escrito dentro da imagem.")
    linhas.append("Campo 'titulo': título curto e positivo.")
    linhas.append("\nResponda SOMENTE com um objeto JSON neste formato: "
                  '{"titulo": "...", "quadros": [{"texto": "...", "tipo": "descritivo", "cena": "...", '
                  '"passos": [1]}]}')
    sistema = ("Você é especialista em comunicação alternativa e em Histórias Sociais para crianças com "
               "Transtorno do Espectro Autista. Escreve frases literais, positivas e curtas, e segue "
               "rigorosamente o formato pedido.")
    return Instrucao(sistema=sistema, usuario="\n".join(linhas), esquema=esquema_roteiro(K, Q))
