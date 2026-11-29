"""API de biblioteca do módulo preditivo (usada por ``python -m protea_m reproduzir``).

    from protea_m.preditivo.api import executar, exportar, estado
    caminhos = executar("configs/preditivo_full.yaml")   # idempotente e retomável
    caminhos["predicoes"]                                   # resultados_tese/preditivo/predicoes_teste.csv

- ``executar`` roda só o que falta (checkpoints por modelo × dobra, por bloco do CEFC e por explicador do
  modelo de operação) e devolve os caminhos das saídas. Se a execução já estiver concluída com o mesmo
  ``config_hash``, não recalcula nada.
- Os checkpoints ficam carimbados com o ``config_hash``; uma configuração científica diferente na mesma
  pasta de saída é recusada (para não misturar resultados).
- ``config_hash`` ignora parâmetros que não mudam os números (processos, threads, backend de GPU).
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from ..caminhos import comando_publico, publico
from .executar import (
    dir_saida,
    etapa_cefc,
    etapa_operacao,
    etapa_preditiva,
    ler_config,
    logger_principal,
)

ETAPAS = ("preditivo", "cefc", "exportar", "operacao")
_IGNORAR = {("_arquivo",), ("n_jobs",), ("cefc", "workers"), ("cefc", "backend"), ("custo", "threads"),
            ("custo", "repeticoes_inferencia"), ("perfil",)}


def _carregar(config) -> dict:
    return ler_config(config) if isinstance(config, (str, Path)) else copy.deepcopy(config)


def hash_config(config) -> str:
    """SHA-256 da parte científica da configuração (estável entre máquinas)."""
    cfg = _carregar(config)
    for chave in _IGNORAR:
        alvo = cfg
        for k in chave[:-1]:
            alvo = alvo.get(k, {}) if isinstance(alvo, dict) else {}
        if isinstance(alvo, dict):
            alvo.pop(chave[-1], None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def caminhos_saida(config) -> dict[str, str]:
    out = dir_saida(_carregar(config))
    return {"diretorio": str(out), "valores": str(out / "valores.json"), "manifesto": str(out / "manifesto.json"),
            "predicoes": str(out / "predicoes_teste.csv"), "tabelas": str(out / "tabelas"),
            "figuras": str(out / "figuras"), "csv": str(out / "csv"),
            "modelo_operacao": str(out / "modelo_operacao"), "execucao": str(out / "execucao.json")}


def estado(config) -> dict:
    """Situação da execução: hash, etapas concluídas e caminhos (sem calcular nada)."""
    cfg = _carregar(config)
    out = dir_saida(cfg)
    reg = out / "execucao.json"
    info = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {}
    h = hash_config(cfg)
    return {"config_hash": h, "mesmo_hash": info.get("config_hash") == h,
            "concluida": bool(info.get("concluida")) and info.get("config_hash") == h,
            "etapas": info.get("etapas", {}), "caminhos": caminhos_saida(cfg)}


def _carimbar(cfg: dict, h: str) -> None:
    ck = dir_saida(cfg) / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    selo = ck / "config_hash.txt"
    if selo.exists():
        antigo = selo.read_text(encoding="utf-8").strip()
        if antigo != h:
            raise RuntimeError(f"checkpoints em {ck} pertencem a outra configuração (hash {antigo[:12]} != {h[:12]}); "
                               "use outra pasta de saída ou apague os checkpoints")
    else:
        selo.write_text(h, encoding="utf-8")


def _registrar(cfg: dict, h: str, etapas: dict, concluida: bool) -> None:
    out = dir_saida(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "execucao.json").write_text(json.dumps({
        "config_hash": h, "config": publico(cfg.get("_arquivo")), "perfil": cfg.get("perfil"), "concluida": concluida,
        "etapas": etapas, "atualizado_em": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "caminhos": {k: publico(v) for k, v in caminhos_saida(cfg).items()}}, ensure_ascii=False, indent=1), encoding="utf-8")


def executar(config, *, etapas=ETAPAS, logger=None, explicador: str | None = None) -> dict[str, str]:
    """Executa (ou retoma) a rodada e devolve os caminhos das saídas. Idempotente."""
    cfg = _carregar(config)
    h = hash_config(cfg)
    st = estado(cfg)
    if st["concluida"] and tuple(etapas) == ETAPAS:
        return st["caminhos"]
    _carimbar(cfg, h)
    lg = logger or logger_principal(cfg)
    feitas = dict(st["etapas"]) if st["mesmo_hash"] else {}
    comando = comando_publico(sys.argv)
    if "preditivo" in etapas:
        etapa_preditiva(cfg, lg)
        feitas["preditivo"] = True
        _registrar(cfg, h, feitas, False)
    if "cefc" in etapas:
        etapa_cefc(cfg, lg)
        feitas["cefc"] = True
        _registrar(cfg, h, feitas, False)
    if "exportar" in etapas:
        from .exportar import exportar_tudo
        exportar_tudo(cfg, lg, comando=comando)
        feitas["exportar"] = True
        _registrar(cfg, h, feitas, False)
    if "operacao" in etapas:
        # O explicador do modelo de operação segue a regra reaplicada aos certificados na calibração de
        # operação (operacao.escolher_explicador_operacao); só um ``explicador`` explícito a substitui.
        modelo = dir_saida(cfg) / "modelo_operacao" / "modelo.json"
        meta = json.loads(modelo.read_text(encoding="utf-8")) if modelo.exists() else {}
        if (meta.get("config_hash") != h or "regra_explicador" not in meta
                or explicador not in (None, "auto", meta.get("explicador_padrao"))):
            etapa_operacao(cfg, lg, explicador)
        if "exportar" in etapas:
            from .exportar import exportar_tudo
            exportar_tudo(cfg, lg, comando=comando, so_manifesto=True)
        feitas["operacao"] = True
    _registrar(cfg, h, feitas, all(feitas.get(e) for e in ETAPAS))
    return caminhos_saida(cfg)


def exportar(config, *, logger=None) -> dict[str, str]:
    """Regera tabelas, figuras, valores.json e manifesto a partir dos checkpoints (sem treinar nada)."""
    from .exportar import exportar_tudo
    cfg = _carregar(config)
    lg = logger or logger_principal(cfg)
    exportar_tudo(cfg, lg, comando=comando_publico(sys.argv))
    return caminhos_saida(cfg)
