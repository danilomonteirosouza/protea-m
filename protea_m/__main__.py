"""CLI do PROTEA-M.

    python -m protea_m config
    python -m protea_m gerar --registros <csv> [--ids ID ...] [--preditivo operacao|arquivo:<csv>|simulado] --saida <dir>
    python -m protea_m prever --registros <csv> --saida predicoes_protea.csv [--preditivo operacao]
    python -m protea_m experimento --predicoes resultados_tese/preditivo/predicoes_teste.csv [--provisorio]
    python -m protea_m clinico formularios | ficticio --saida <dir> | analisar --dados <dir> --saida <dir>

O módulo preditivo tem a própria CLI: ``python -m protea_m.preditivo``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_config(a):
    from .generativo.config import carregar_config
    print(json.dumps(carregar_config(a.config).publico(), ensure_ascii=False, indent=2))


def _cmd_gerar(a):
    from .generativo.config import carregar_config
    from .generativo.pipeline import Gerador
    from .integracao import criar_preditor, gerar_historias, ler_registros
    regs = ler_registros(a.registros)
    if a.ids:
        regs = [r for r in regs if str(r["id"]) in set(a.ids)]
    if a.limite:
        regs = regs[: a.limite]
    if not regs:
        sys.exit("nenhum registro selecionado")
    g = Gerador(carregar_config(a.config))
    out = gerar_historias(regs, criar_preditor(a.preditivo, a.explicador), a.saida, g, gerar_imagem=not a.sem_imagem)
    Path(a.saida).mkdir(parents=True, exist_ok=True)
    (Path(a.saida) / "resumo.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in out:
        print(f"{r['id']}: {r['kappa']} nível previsto {r['nivel_previsto']} ({r['decisao_cefc']}) -> efetivo "
              f"{r['nivel_efetivo']}; tentativas {r['n_tentativas']}; contingência {r['contingencia']}; {r['pasta']}")


def _cmd_prever(a):
    from .integracao import criar_preditor, ler_registros, salvar_predicoes
    regs = ler_registros(a.registros)
    p = salvar_predicoes(criar_preditor(a.preditivo, a.explicador).prever(regs), a.saida)
    print(f"{len(regs)} predições em {p}")


def _cmd_experimento(a):
    from .generativo.config import carregar_config
    from .generativo.experimento import SAIDA_PADRAO, executar
    from .generativo.pipeline import Gerador
    geradores = []
    for spec in a.provedores_texto or [None]:
        sob = {}
        if spec:  # "provedor:modelo" (o modelo pode conter ':')
            prov, _, modelo = spec.partition(":")
            sob = {"PROTEA_LLM_PROVIDER": prov, "PROTEA_LLM_MODEL": modelo or None}
        geradores.append(Gerador(carregar_config(a.config, sob)))
    m = executar(a.predicoes, a.explicador, a.n_por_estrato, a.semente_amostra, a.saida or SAIDA_PADRAO,
                 geradores, provisorio=a.provisorio, comando=" ".join(sys.argv))
    print(json.dumps({"historias": len(m["amostra"]["ids"]), "estratos": m["amostra"]["estratos"],
                      "tempo_s": m["tempo_execucao_s"]}, ensure_ascii=False))


def _cmd_clinico(a):
    if a.acao == "formularios":
        from .clinico.formularios import DIR_MODELOS, escrever_modelos
        for p in escrever_modelos(a.saida or DIR_MODELOS):
            print(p)
    elif a.acao == "ficticio":
        from .clinico.ficticio import gerar
        from .generativo.experimento import MARSOCH
        print(gerar(a.saida, a.marsoch or MARSOCH), "(DADOS FICTÍCIOS: nunca usar na tese)")
    elif a.acao == "analisar":
        from .clinico.analise import analisar
        from .generativo.experimento import MARSOCH
        print(analisar(a.dados, a.saida, a.marsoch or MARSOCH))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m protea_m", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML do generativo (padrão: configs/generativo.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config", help="mostra a configuração efetiva (sem chaves)").set_defaults(f=_cmd_config)

    p = sub.add_parser("gerar", help="registro/formulário → predição → História Social → pasta")
    p.add_argument("--registros", required=True, help="CSV da MARSOCH ou do formulário de coleta (83 variáveis)")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--limite", type=int)
    p.add_argument("--preditivo", default="operacao")
    p.add_argument("--explicador")
    p.add_argument("--saida", required=True)
    p.add_argument("--sem-imagem", action="store_true")
    p.set_defaults(f=_cmd_gerar)

    p = sub.add_parser("prever", help="predições do modelo de operação para a validação clínica")
    p.add_argument("--registros", required=True)
    p.add_argument("--preditivo", default="operacao")
    p.add_argument("--explicador")
    p.add_argument("--saida", required=True)
    p.set_defaults(f=_cmd_prever)

    p = sub.add_parser("experimento", help="saídas da tese do módulo generativo (resultados_tese/generativo)")
    p.add_argument("--predicoes", required=True)
    p.add_argument("--explicador")
    p.add_argument("--n-por-estrato", type=int, default=3)
    p.add_argument("--semente-amostra", type=int, default=20261128)
    p.add_argument("--saida")
    p.add_argument("--provisorio", action="store_true")
    p.add_argument("--provedores-texto", nargs="*",
                   help="um ou mais 'provedor:modelo' (o primeiro é o principal); padrão: configuração")
    p.set_defaults(f=_cmd_experimento)

    p = sub.add_parser("clinico", help="validação clínica")
    p.add_argument("acao", choices=["formularios", "ficticio", "analisar"])
    p.add_argument("--dados")
    p.add_argument("--saida")
    p.add_argument("--marsoch")
    p.set_defaults(f=_cmd_clinico)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
