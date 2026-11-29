"""CLI do módulo preditivo.

    python -m protea_m.preditivo executar --config configs/preditivo_full.yaml
    python -m protea_m.preditivo preditivo --config ...   # só a CV aninhada dos modelos
    python -m protea_m.preditivo cefc --config ...        # só os blocos do CEFC
    python -m protea_m.preditivo operacao --config ...    # modelo de operação congelado
    python -m protea_m.preditivo exportar --config ...    # tabelas, figuras, valores.json
Todas as etapas são retomáveis (checkpoints em <saida>/checkpoints).
"""
from __future__ import annotations

import argparse
import sys
import time

from .executar import (etapa_cefc, etapa_operacao, etapa_preditiva, ler_config, logger_principal,
                       resumo_tempo)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m protea_m.preditivo")
    ap.add_argument("comando", choices=["executar", "preditivo", "cefc", "operacao", "exportar"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--explicador", default=None, help="explicador padrão do modelo de operação")
    a = ap.parse_args(argv)
    cfg = ler_config(a.config)
    lg = logger_principal(cfg)
    t0 = time.time()
    lg.info(f"comando={a.comando} config={cfg['_arquivo']} perfil={cfg.get('perfil')}")
    if a.comando in ("executar", "preditivo"):
        etapa_preditiva(cfg, lg)
    if a.comando in ("executar", "cefc"):
        etapa_cefc(cfg, lg)
    if a.comando == "operacao":
        etapa_operacao(cfg, lg, a.explicador)
    if a.comando in ("executar", "exportar"):
        from .exportar import exportar_tudo
        escolhido = exportar_tudo(cfg, lg, comando=" ".join(sys.argv))
        if a.comando == "executar":
            etapa_operacao(cfg, lg, a.explicador or escolhido)
            exportar_tudo(cfg, lg, comando=" ".join(sys.argv), so_manifesto=True)
    lg.info(f"fim comando={a.comando} em {resumo_tempo(t0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
