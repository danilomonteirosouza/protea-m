"""Composição determinística da página (grade de 2 colunas, célula vazia quando Q é ímpar).

Usada pelo renderizador offline e pelos provedores que geram uma ilustração por quadro
(modelos de difusão locais não escrevem texto legível em português; o texto do quadro é
então composto aqui, com a fonte DejaVu Sans).
"""
from __future__ import annotations

import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .visual import PromptVisual

LARGURA = 1240
MARGEM = 40
ESPACO = 28
ALTURA_TITULO = 110
ALTURA_LEGENDA = 120
FUNDO = (255, 255, 255)
BORDA = (70, 70, 70)
PALETA_SUAVE = [(222, 235, 247), (229, 245, 224), (254, 240, 217), (239, 237, 245), (253, 224, 221),
                (224, 243, 248)]


@lru_cache(maxsize=16)
def fonte(tamanho: int, negrito: bool = False):
    nomes = ["DejaVuSans-Bold.ttf" if negrito else "DejaVuSans.ttf"]
    try:
        import matplotlib
        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for n in nomes:
            if (base / n).exists():
                return ImageFont.truetype(str(base / n), tamanho)
    except Exception:
        pass
    try:
        return ImageFont.truetype(nomes[0], tamanho)
    except OSError:
        return ImageFont.load_default()


def _quebrar(draw, texto, fnt, largura):
    for n in range(60, 5, -2):
        linhas = textwrap.wrap(texto, width=n)
        if all(draw.textlength(li, font=fnt) <= largura for li in linhas):
            return linhas
    return textwrap.wrap(texto, width=6)


def _texto_centralizado(draw, caixa, texto, fnt, cor=(20, 20, 20), max_linhas=None):
    x0, y0, x1, y1 = caixa
    linhas = _quebrar(draw, texto, fnt, x1 - x0 - 20)
    if max_linhas and len(linhas) > max_linhas:
        linhas = linhas[:max_linhas]
        linhas[-1] = linhas[-1].rstrip(".,; ") + "…"
    alt = fnt.size + 8
    y = y0 + ((y1 - y0) - alt * len(linhas)) / 2
    for li in linhas:
        w = draw.textlength(li, font=fnt)
        draw.text((x0 + (x1 - x0 - w) / 2, y), li, font=fnt, fill=cor)
        y += alt


def ilustracao_offline(cena: str, j: int, lado: int) -> Image.Image:
    """Ilustração substituta determinística: fundo suave, número do quadro e a cena descrita."""
    img = Image.new("RGB", (lado, lado), PALETA_SUAVE[(j - 1) % len(PALETA_SUAVE)])
    d = ImageDraw.Draw(img)
    d.ellipse((lado / 2 - 46, 34, lado / 2 + 46, 126), outline=BORDA, width=4)
    _texto_centralizado(d, (lado / 2 - 46, 34, lado / 2 + 46, 126), str(j), fonte(48, True))
    _texto_centralizado(d, (24, 150, lado - 24, lado - 24), cena, fonte(22), cor=(60, 60, 60), max_linhas=12)
    return img


def compor_pagina(pv: PromptVisual, ilustracoes: list[Image.Image | None], rodape: str = "") -> Image.Image:
    Q = len(pv.cenas)
    linhas = pv.grade["linhas"]
    lado = (LARGURA - 2 * MARGEM - ESPACO) // 2
    alt_leg = ALTURA_LEGENDA if pv.imprimir_texto else 0
    altura = ALTURA_TITULO + linhas * (lado + alt_leg + ESPACO) + MARGEM + 40
    pag = Image.new("RGB", (LARGURA, altura), FUNDO)
    d = ImageDraw.Draw(pag)
    _texto_centralizado(d, (MARGEM, 20, LARGURA - MARGEM, ALTURA_TITULO - 10), pv.titulo, fonte(40, True))
    for j in range(Q):
        lin, col = j // 2, j % 2
        x = MARGEM + col * (lado + ESPACO)
        y = ALTURA_TITULO + lin * (lado + alt_leg + ESPACO)
        ilu = ilustracoes[j] if j < len(ilustracoes) else None
        if ilu is None:
            ilu = ilustracao_offline(pv.cenas[j], j + 1, lado)
        pag.paste(ilu.convert("RGB").resize((lado, lado)), (x, y))
        d.rectangle((x, y, x + lado, y + lado + alt_leg), outline=BORDA, width=3)
        if pv.imprimir_texto:
            _texto_centralizado(d, (x, y + lado, x + lado, y + lado + alt_leg), pv.textos[j], fonte(36, True))
    # célula vazia (Q ímpar): permanece em branco
    if rodape:
        d.text((MARGEM, altura - 40), rodape, font=fonte(16), fill=(120, 120, 120))
    return pag
