"""Chave de rastreabilidade κ_i: registro, especificação s_i, cenário, provedores e versões, semente."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .. import __version__


def semente_historia(semente_global: int, id_registro: str) -> int:
    """Semente própria de cada história (estável para o mesmo registro e a mesma semente global)."""
    h = hashlib.sha256(f"{int(semente_global)}:{id_registro}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def chave_kappa(componentes: dict) -> str:
    bruto = json.dumps(componentes, ensure_ascii=False, sort_keys=True, default=str)
    return "PM-" + hashlib.sha256(bruto.encode("utf-8")).hexdigest()[:16].upper()


def montar_kappa(id_registro: str, especificacao: dict, cenario: dict, idioma: str, provedor_texto: dict,
                 provedor_imagem: dict, semente_global: int, semente: int, versao_modelo_preditivo: str,
                 hash_instrucao: str, hash_roteiro: str) -> dict:
    componentes = {
        "registro": id_registro,
        "especificacao": especificacao,
        "cenario": cenario,
        "idioma": idioma,
        "provedor_texto": provedor_texto,
        "provedor_imagem": provedor_imagem,
        "semente_global": int(semente_global),
        "semente": int(semente),
        "versao_codigo": f"protea_m {__version__}",
        "versao_modelo_preditivo": versao_modelo_preditivo,
        "hash_instrucao": hash_instrucao,
        "hash_roteiro": hash_roteiro,
    }
    return {"kappa": chave_kappa(componentes), "componentes": componentes,
            "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def hash_objeto(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]
