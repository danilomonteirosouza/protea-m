"""CLI do módulo preditivo.

    python -m protea_m.preditivo executar --config configs/preditivo_full.yaml   # tudo, retomável e idempotente
    python -m protea_m.preditivo preditivo --config ...   # só a CV aninhada dos modelos
    python -m protea_m.preditivo cefc --config ...        # só os blocos do CEFC
    python -m protea_m.preditivo operacao --config ...    # modelo de operação congelado
    python -m protea_m.preditivo exportar --config ...    # tabelas, figuras, valores.json, manifesto
    python -m protea_m.preditivo estado --config ...      # hash da configuração e etapas concluídas
    python -m protea_m.preditivo verificar --config ...   # conferência das saídas
Todas as etapas são retomáveis (checkpoints em <saida>/checkpoints).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .executar import dir_saida, ler_config, logger_principal, resumo_tempo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m protea_m.preditivo")
    ap.add_argument("comando", choices=["executar", "preditivo", "cefc", "operacao", "exportar", "estado",
                                        "verificar"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--explicador", default=None, help="explicador padrão do modelo de operação")
    a = ap.parse_args(argv)
    from . import api
    cfg = ler_config(a.config)
    if a.comando == "estado":
        print(json.dumps(api.estado(cfg), ensure_ascii=False, indent=1))
        return 0
    if a.comando == "verificar":
        from .verificar import verificar
        problemas = verificar(dir_saida(cfg), completo=cfg.get("perfil") == "full")
        print("OK: todas as conferências passaram" if not problemas else "\n".join(problemas))
        return 1 if problemas else 0
    lg = logger_principal(cfg)
    t0 = time.time()
    lg.info(f"comando={a.comando} config={cfg['_arquivo']} perfil={cfg.get('perfil')}")
    etapas = {"executar": api.ETAPAS, "preditivo": ("preditivo",), "cefc": ("cefc",),
              "operacao": ("operacao",), "exportar": ("exportar",)}[a.comando]
    caminhos = api.executar(cfg, etapas=etapas, logger=lg, explicador=a.explicador)
    lg.info(f"fim comando={a.comando} em {resumo_tempo(t0)} | saídas em {caminhos['diretorio']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
