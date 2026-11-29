"""Idioma ℓ: vocabulário controlado e funções de texto usadas por Γ e por V."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml

RECURSOS = Path(__file__).with_name("recursos")
_PALAVRA = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'][0-9A-Za-zÀ-ÖØ-öø-ÿ]+)*")


def normalizar(texto: str) -> str:
    """Minúsculas, sem acentos, espaços simples."""
    t = unicodedata.normalize("NFKD", str(texto).lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", t).strip()


def palavras(texto: str) -> list[str]:
    """Palavras do texto (hífen e apóstrofo unem; pontuação é ignorada)."""
    return _PALAVRA.findall(str(texto))


def contar_palavras(texto: str) -> int:
    return len(palavras(texto))


def _sem_acento(texto: str) -> str:
    t = unicodedata.normalize("NFKD", str(texto).lower())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def _formas_regulares(inf: str) -> set[str]:
    """Formas usuais de um verbo regular (antes da normalização, para tratar ç/c/g)."""
    inf = str(inf).lower()
    raiz, term = inf[:-2], inf[-2:]
    f = {inf}
    if term == "ar":
        if raiz.endswith("ç"):
            sub = raiz[:-1] + "c"
        elif raiz.endswith("c"):
            sub = raiz[:-1] + "qu"
        elif raiz.endswith("g"):
            sub = raiz + "u"
        else:
            sub = raiz
        f |= {raiz + "o", raiz + "a", raiz + "amos", raiz + "am", raiz + "ando",
              sub + "e", sub + "em", sub + "emos"}
    elif term in ("er", "ir"):
        vog = term[0]
        sub = raiz[:-1] + "ç" if raiz.endswith("c") else raiz
        f |= {sub + "o", raiz + "e", raiz + vog + "mos", raiz + "em", raiz + vog + "ndo",
              sub + "a", sub + "am", sub + "amos"}
    return {normalizar(x) for x in f}


@dataclass
class Idioma:
    codigo: str
    dados: dict = field(repr=False)
    verbos: frozenset = field(default_factory=frozenset, repr=False)

    @property
    def negadores(self) -> list[str]:
        return [normalizar(x) for x in self.dados.get("negadores", [])]

    def eh_verbo(self, token: str) -> bool:
        return normalizar(token) in self.verbos

    def contar_acoes(self, frase: str) -> int:
        """Nº de ações: segmentos (separados por vírgula, 'e', 'depois'...) com forma verbal."""
        t = " " + normalizar(frase) + " "
        seps = sorted({_sem_acento(s) for s in self.dados["separadores_acao"]}, key=len, reverse=True)
        padrao = "|".join(re.escape(s) for s in seps)
        segmentos = re.split(padrao, t)
        n = 0
        for seg in segmentos:
            if any(self.eh_verbo(p) for p in palavras(seg)):
                n += 1
        return n

    def encontrar(self, texto: str, termos: Iterable[str], respeitar_negacao: bool = True) -> list[str]:
        """Termos presentes (comparação normalizada, em fronteira de palavra).

        Com ``respeitar_negacao``, ocorrências precedidas por um negador até 3 palavras
        antes (ex.: "sem luzes piscando") não são contadas.
        """
        t = normalizar(texto)
        achados = []
        neg = set(self.negadores)
        for termo in termos:
            tn = normalizar(termo)
            if not tn:
                continue
            for m in re.finditer(r"(?<![0-9a-z])" + re.escape(tn) + r"(?![0-9a-z])", t):
                antes = palavras(t[: m.start()])[-3:]
                if respeitar_negacao and any(p in neg for p in antes):
                    continue
                achados.append(termo)
                break
        return achados

    def contem_prefixo(self, texto: str, prefixos: Iterable[str]) -> bool:
        """Verdadeiro se alguma palavra (ou expressão) começa por um dos prefixos."""
        t = " " + normalizar(texto)
        return any((" " + normalizar(p)) in t for p in prefixos)


@lru_cache(maxsize=8)
def carregar_idioma(codigo: str = "pt-BR") -> Idioma:
    caminho = RECURSOS / f"{codigo}.yaml"
    if not caminho.exists():
        raise FileNotFoundError(f"idioma sem recursos: {caminho}")
    dados = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    verbos: set[str] = set()
    for v in dados.get("verbos_regulares", []):
        verbos |= _formas_regulares(v)
    verbos |= {normalizar(v) for v in dados.get("formas_irregulares", [])}
    verbos -= {normalizar(v) for v in dados.get("formas_excluidas", [])}
    return Idioma(codigo=dados["codigo"], dados=dados, verbos=frozenset(verbos))
