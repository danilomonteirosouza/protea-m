"""Cenário ω = (e, E, z) (Eq. cenario), lido de ``configs/cenarios/<id>.yaml``."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

RAIZ = Path(__file__).resolve().parents[2]
DIR_CENARIOS = RAIZ / "configs" / "cenarios"

MODALIDADE_RESTRICAO = {
    "auditiva": "hs_restricao_auditiva",
    "visual": "hs_restricao_visual",
    "tatil": "hs_restricao_tatil",
    "vestibular": "hs_restricao_vestibular",
    "oral": "hs_restricao_oral",
}


class _Padrao(dict):
    def __missing__(self, k):  # placeholders desconhecidos ficam como estão
        return "{" + k + "}"


@dataclass
class Cenario:
    id: str
    versao: str
    nome: str
    tema: str
    titulo_modelo: str
    passos: list[dict]
    orientacao: dict
    autorregulacao: dict
    estimulos: list[dict]
    z: dict = field(default_factory=dict)
    origem: str = ""

    @property
    def K(self) -> int:
        return len(self.passos)

    def com_z(self, z: Mapping[str, Any] | None) -> "Cenario":
        """Cópia com os campos z da criança (valores vazios mantêm o padrão)."""
        novo = dict(self.z)
        for k, v in (z or {}).items():
            if v not in (None, ""):
                novo[k] = v
        return Cenario(self.id, self.versao, self.nome, self.tema, self.titulo_modelo, self.passos,
                       self.orientacao, self.autorregulacao, self.estimulos, novo, self.origem)

    def preencher(self, texto: str) -> str:
        return str(texto).format_map(_Padrao({k: v for k, v in self.z.items()}))

    def estimulos_restritos(self, restricoes_ativas: list[str]) -> list[dict]:
        return [e for e in self.estimulos if MODALIDADE_RESTRICAO.get(e["modalidade"]) in restricoes_ativas]

    def termos_proibidos(self, restricao: str) -> list[str]:
        out: list[str] = []
        for e in self.estimulos:
            if MODALIDADE_RESTRICAO.get(e["modalidade"]) == restricao:
                out += list(e.get("termos_proibidos", []))
        return out

    def para_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "versao", "nome", "tema", "titulo_modelo", "passos",
                                              "orientacao", "autorregulacao", "estimulos", "z")}

    def hash(self) -> str:
        bruto = json.dumps(self.para_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(bruto.encode("utf-8")).hexdigest()[:12]


def carregar_cenario(ref: str | Path = "inundacao") -> Cenario:
    """Carrega pelo id (``configs/cenarios/<id>.yaml``) ou por um caminho de arquivo."""
    p = Path(ref)
    if not p.suffix:
        p = DIR_CENARIOS / f"{ref}.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    ids = [int(x["id"]) for x in d["passos"]]
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("os passos do cenário devem ter ids 1..K, em ordem")
    return Cenario(id=d["id"], versao=str(d.get("versao", "")), nome=d["nome"], tema=d["tema"],
                   titulo_modelo=d["titulo_modelo"], passos=d["passos"], orientacao=d["orientacao"],
                   autorregulacao=d["autorregulacao"], estimulos=d.get("estimulos", []), z=dict(d.get("z", {})),
                   origem=str(p))
