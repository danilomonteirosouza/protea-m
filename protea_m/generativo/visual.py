"""Instrução visual prompt_i = ψ(H_i, s_i) = Concat(Estilo(s_i), Grade(Q_i), cenas, textos) (Eq. prompt_visual)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .especificacao import Especificacao

# Estilo(s): representação visual (Matriz de Comunicação) em instruções de estilo.
ESTILO_REPRESENTACAO = {
    "pt": [
        "fotografia realista do ambiente da criança, com um objeto de referência concreto em destaque",
        "fotografia realista, com o adulto modelando um gesto convencional (apontar, acenar)",
        "desenho realista, que se parece com o objeto e a situação reais",
        "pictogramas simples de contorno preto sobre fundo branco, com a palavra escrita",
        "ilustração de livro infantil, simples e clara",
    ],
    "en": [
        "realistic photograph of a child at home, one concrete reference object clearly visible",
        "realistic photograph, adult modeling a conventional gesture such as pointing",
        "realistic illustration that looks like the real objects and place",
        "simple flat pictogram, bold black outline, plain white background, AAC symbol style",
        "simple children's picture book illustration, clear shapes",
    ],
}
ESTILO_VISUAL_RESTRITO = {
    "pt": "paleta suave de cores pastel, fundo limpo, um único foco por quadro, sem luzes piscando, "
          "clarões, relâmpagos ou cores saturadas",
    "en": "soft pastel colors, plain clean background, single focus, calm lighting",
}
ESTILO_GERAL = {
    "pt": "cenas calmas e seguras, pessoas com expressão tranquila, sem texto dentro dos desenhos",
    "en": "calm and safe scene, people with relaxed expressions, no text, no letters",
}
NEGATIVO_EN = ("text, letters, watermark, flashing lights, lightning, scary, dark, saturated colors, "
               "blood, injury, crowded")


@dataclass
class PromptVisual:
    """ψ(H_i, s_i) com as partes estruturadas (usadas pelos provedores que geram por quadro)."""

    texto: str
    estilo: str
    grade: dict
    cenas: list[str]
    textos: list[str]
    titulo: str
    imprimir_texto: bool
    estilo_en: str
    negativo_en: str

    def para_dict(self) -> dict:
        return asdict(self)


def estilo(s: Especificacao, idioma: str = "pt") -> str:
    partes = [ESTILO_REPRESENTACAO[idioma][s.hs_representacao_visual]]
    if s.hs_restricao_visual:
        partes.append(ESTILO_VISUAL_RESTRITO[idioma])
    partes.append(ESTILO_GERAL[idioma])
    return "; ".join(partes)


def grade(Q: int) -> dict:
    """Duas colunas e ⌈Q/2⌉ linhas; célula vazia quando Q é ímpar."""
    linhas = math.ceil(Q / 2)
    celulas = [{"quadro": j + 1, "linha": j // 2 + 1, "coluna": j % 2 + 1} for j in range(Q)]
    vazias = [{"linha": linhas, "coluna": 2}] if Q % 2 else []
    return {"colunas": 2, "linhas": linhas, "celulas": celulas, "celulas_vazias": vazias}


def psi(h: dict, s: Especificacao) -> PromptVisual:
    Q = len(h["quadros"])
    g = grade(Q)
    est = estilo(s, "pt")
    imprimir = s.hs_texto > 0
    partes = [f"Página única de história em quadrinhos. Estilo: {est}.",
              f"Grade: {g['colunas']} colunas e {g['linhas']} linhas, {Q} quadros numerados da esquerda para a "
              f"direita e de cima para baixo" + ("; a última célula fica vazia." if g["celulas_vazias"] else ".")]
    for j, q in enumerate(h["quadros"], 1):
        partes.append(f"Quadro {j}: {q['cena']}.")
    if imprimir:
        for j, q in enumerate(h["quadros"], 1):
            partes.append(f'Texto do quadro {j}, abaixo da imagem: "{q["texto"]}".')
    else:
        partes.append("Sem texto na página (o adulto narra).")
    return PromptVisual(
        texto="\n".join(partes), estilo=est, grade=g, cenas=[q["cena"] for q in h["quadros"]],
        textos=[q["texto"] for q in h["quadros"]], titulo=h["titulo"], imprimir_texto=imprimir,
        estilo_en=estilo(s, "en"), negativo_en=NEGATIVO_EN,
    )
