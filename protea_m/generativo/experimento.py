"""Saídas da tese para o módulo generativo (contrato, seção 4.2) em ``resultados_tese/generativo/``.

- amostra: registros de teste (predições do ensemble de ELMs) estratificados por nível previsto ×
  decisão do CEFC, com semente fixa;
- tab:resultados_generativo e tab:violacoes_validacao (corpos booktabs);
- exemplos fig:hs_presimbolica, fig:hs_simbolica e fig:hs_conservadora (PNG + JSON + s_i + κ_i);
- valores.json e manifesto.json.

Regra de escolha dos exemplos (fixada antes da geração): o primeiro registro da amostra, em ordem
de id, com (pré-simbólico) nível previsto I–IV e EXPLICAR; (simbólico) V–VII e EXPLICAR;
(conservador) ABSTER.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .. import __version__
from ..caminhos import comando_publico, publico
from ..clinico.saida import fmt
from ..integracao import PreditorArquivo
from .pipeline import Gerador
from .validacao import CONDICOES, ROTULO_CONDICAO

RAIZ = Path(__file__).resolve().parents[2]
MARSOCH = Path(os.environ.get("PROTEA_MARSOCH_CSV") or RAIZ.parent / "marsoch" / "v2" / "marsoch_v2.csv")
SAIDA_PADRAO = RAIZ / "resultados_tese" / "generativo"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def amostrar(pred: PreditorArquivo, n_por_estrato: int, semente: int) -> list[str]:
    estratos: dict[tuple, list[str]] = {}
    for ident in sorted(pred.linhas):
        s = pred.saida(ident)
        if s is not None:
            estratos.setdefault((s.nivel_previsto, s.decisao_cefc), []).append(ident)
    rng = random.Random(semente)
    escolhidos = []
    for chave in sorted(estratos):
        ids = estratos[chave]
        escolhidos += sorted(rng.sample(ids, min(n_por_estrato, len(ids))))
    return escolhidos


def _media_dp(x: list[float], casas: int = 1) -> str:
    if not x:
        return "---"
    dp = statistics.stdev(x) if len(x) > 1 else 0.0
    return f"{fmt(statistics.mean(x), casas)} $\\pm$ {fmt(dp, casas)}"


def _versoes() -> dict:
    pacotes = {}
    for p in ("numpy", "pandas", "pyyaml", "pillow", "requests", "torch", "diffusers", "transformers",
              "accelerate", "scipy", "statsmodels", "matplotlib"):
        try:
            pacotes[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return pacotes


def _slug(g: Gerador) -> str:
    return f"{g.ptxt.nome}_{g.ptxt.modelo}".replace(":", "-").replace("/", "-")


def _indicadores(resultados) -> dict:
    n = len(resultados)
    v1 = sum(r.valido_primeira for r in resultados)
    vcont = sum(r.contingencia for r in resultados)
    viol = {c: 0 for c in CONDICOES}
    rejeitadas = erros_prov = 0
    for r in resultados:
        for t in r.tentativas:
            if not t.valido:
                rejeitadas += 1
                erros_prov += bool(t.erro)
                for c in t.violadas:
                    viol[c] += 1
    return {"n": n, "n_cons": sum(r.especificacao["conservador"] for r in resultados), "v1": v1,
            "vdep": n - v1 - vcont, "vcont": vcont, "tent": [len(r.tentativas) for r in resultados],
            "trot": [r.tempo_roteiro_s for r in resultados], "timg": [r.tempo_imagem_s for r in resultados],
            "viol": viol, "rejeitadas": rejeitadas, "erros_prov": erros_prov,
            "erros_img": sum(r.erro_imagem is not None for r in resultados)}


def _pct(k, n):
    return k / n if n else float("nan")


ROTULOS_RESUMO = [
    "Histórias geradas",
    r"Histórias em formato conservador (decisão \textsc{Abster})",
    "Roteiros válidos na primeira tentativa",
    "Roteiros válidos após novas tentativas",
    "Roteiros de contingência",
    r"Tentativas por roteiro (média $\pm$ DP)",
    r"Tempo de geração do roteiro (s, média $\pm$ DP)",
    r"Tempo de geração da página (s, média $\pm$ DP)",
]


def _coluna(I: dict) -> list[str]:
    n = I["n"]
    return [str(n), str(I["n_cons"]), fmt(_pct(I["v1"], n), 1, True) + r"\%",
            fmt(_pct(I["vdep"], n), 1, True) + r"\%", fmt(_pct(I["vcont"], n), 1, True) + r"\%",
            _media_dp(I["tent"], 2), _media_dp(I["trot"], 1), _media_dp(I["timg"], 1)]


def _gravar_tabela(caminho: Path, linhas: list[list[str]]) -> None:
    caminho.write_text("\n".join(" & ".join(l) + r" \\" for l in linhas) + "\n", encoding="utf-8")


CRITERIOS_EXEMPLOS = {
    "hs_presimbolica": lambda r: r.saida_preditiva["nivel_previsto"] <= 4 and r.saida_preditiva["decisao_cefc"] == "EXPLICAR",
    "hs_simbolica": lambda r: r.saida_preditiva["nivel_previsto"] >= 5 and r.saida_preditiva["decisao_cefc"] == "EXPLICAR",
    "hs_conservadora": lambda r: r.saida_preditiva["decisao_cefc"] == "ABSTER",
}


def executar(predicoes: str | Path, explicador: str | None = None, n_por_estrato: int = 3,
             semente_amostra: int = 20261128, destino: str | Path = SAIDA_PADRAO,
             geradores: list[Gerador] | Gerador | None = None, provisorio: bool = False, comando: str = "") -> dict:
    """Gera a amostra com cada provedor de texto; o primeiro é o principal (exemplos e violações)."""
    from .especificacao import Especificacao

    t_inicio = time.perf_counter()
    destino, predicoes = Path(destino), Path(predicoes)
    if explicador is None:
        adotado = predicoes.parent / "cefc_explicador_adotado.json"
        if adotado.exists():
            explicador = json.loads(adotado.read_text(encoding="utf-8")).get("explicador")
    pred = PreditorArquivo(predicoes, explicador)
    with MARSOCH.open(encoding="utf-8") as f:
        base = {r["id"]: r for r in csv.DictReader(f)}
    ids = amostrar(pred, n_por_estrato, semente_amostra)
    if geradores is None:
        geradores = [Gerador()]
    elif isinstance(geradores, Gerador):
        geradores = [geradores]
    shutil.rmtree(destino / "historias", ignore_errors=True)
    (destino / "historias").mkdir(parents=True, exist_ok=True)
    if not provisorio:  # execução definitiva: remove o aviso deixado por execuções provisórias anteriores
        (destino / "PROVISORIO.md").unlink(missing_ok=True)

    por_prov = []
    for g in geradores:
        slug = _slug(g)
        resultados = []
        for i, ident in enumerate(ids, 1):  # Fase 1: roteiros (P_txt) e tradução das cenas
            res = g.roteirizar(pred.saida(ident), base[ident])
            resultados.append(res)
            print(f"[{slug} roteiro {i}/{len(ids)}] {ident} tentativas={len(res.tentativas)} "
                  f"contingencia={res.contingencia}", flush=True)
        g.liberar_texto()  # libera a GPU antes do P_img
        for i, res in enumerate(resultados, 1):  # Fase 2: páginas
            g.ilustrar(res, destino / "historias" / slug / res.id)
            print(f"[{slug} pagina {i}/{len(ids)}] {res.id} {res.tempo_imagem_s:.1f}s erro={res.erro_imagem}",
                  flush=True)
        if hasattr(g.pimg, "liberar"):
            g.pimg.liberar()
        por_prov.append((g, slug, resultados, _indicadores(resultados)))

    # ---------------------------------------------------------------- cópias JPEG das páginas (versionáveis)
    from .pagina import salvar_jpeg
    for png in sorted((destino / "historias").glob("*/*/pagina.png")):
        salvar_jpeg(png)

    # ---------------------------------------------------------------- tabelas
    colunas = [_coluna(I) for *_x, I in por_prov]
    linhas_res = [[rot] + [c[k] for c in colunas] for k, rot in enumerate(ROTULOS_RESUMO)]
    g0, slug0, resultados, I0 = por_prov[0]
    linhas_viol = [[ROTULO_CONDICAO[c], str(I0["viol"][c])] for c in CONDICOES]
    (destino / "tabelas").mkdir(parents=True, exist_ok=True)
    _gravar_tabela(destino / "tabelas" / "tab_resultados_generativo.tex", linhas_res)
    _gravar_tabela(destino / "tabelas" / "tab_violacoes_validacao.tex", linhas_viol)
    cab = [r"\textbf{Indicador}"] + [r"\textbf{" + f"{g.ptxt.modelo} + {g.pimg.modelo}" + "}" for g, *_x in por_prov]
    _gravar_tabela(destino / "tabelas" / "tab_resultados_generativo_cabecalho.tex", [cab])

    # ---------------------------------------------------------------- exemplos (provedor principal)
    exemplos = {}
    (destino / "figuras").mkdir(parents=True, exist_ok=True)
    escolhidos = {}
    arq_ex = RAIZ / "configs" / "exemplos_tese.yaml"
    if arq_ex.exists():
        import yaml
        escolhidos = yaml.safe_load(arq_ex.read_text(encoding="utf-8")) or {}
    for nome, crit in CRITERIOS_EXEMPLOS.items():
        cand = sorted((r for r in resultados if crit(r)), key=lambda r: r.id)
        pasta_ex = destino / "exemplos" / nome
        shutil.rmtree(pasta_ex, ignore_errors=True)
        if not cand:
            exemplos[nome] = None
            continue
        preferido = [r for r in cand if r.id == escolhidos.get(nome)]
        r = preferido[0] if preferido else cand[0]
        shutil.copytree(destino / "historias" / slug0 / r.id, pasta_ex)
        shutil.copy(pasta_ex / "pagina.png", destino / "figuras" / f"{nome}.png")
        shutil.copy(pasta_ex / "pagina.jpg", destino / "figuras" / f"{nome}.jpg")
        exemplos[nome] = {"id": r.id, "kappa": r.kappa["kappa"], "nivel_previsto": r.saida_preditiva["nivel_previsto"],
                          "decisao_cefc": r.saida_preditiva["decisao_cefc"], "contingencia": r.contingencia,
                          "n_tentativas": len(r.tentativas), "escolha": "autor" if preferido else "regra",
                          "especificacao": Especificacao.de_dict(r.especificacao).descricao()}

    # ---------------------------------------------------------------- valores
    def val(v, texto):
        return {"valor": v, "texto": texto}

    valores = {"gen_R": val(g0.cfg.max_tentativas, str(g0.cfg.max_tentativas)),
               "gen_semente_amostra": val(semente_amostra, str(semente_amostra)),
               "gen_semente_geracao": val(g0.cfg.semente, str(g0.cfg.semente)),
               "gen_n_por_estrato": val(n_por_estrato, str(n_por_estrato)),
               "gen_provedor_principal": val(None, f"{g0.ptxt.nome} {g0.ptxt.modelo}"),
               "gen_provedor_imagem": val(None, f"{g0.pimg.nome} {g0.pimg.modelo}")}
    for k, (g, slug, _r, I) in enumerate(por_prov):
        pre = "gen" if k == 0 else f"gen_{slug}"
        n = I["n"]
        media = (lambda x, c: round(statistics.mean(x), c) if x else None)
        valores.update({
            f"{pre}_provedor_texto": val(None, f"{g.ptxt.nome} {g.ptxt.modelo}"),
            f"{pre}_n_historias": val(n, str(n)),
            f"{pre}_n_conservador": val(I["n_cons"], str(I["n_cons"])),
            f"{pre}_pct_valido_primeira": val(round(100 * _pct(I["v1"], n), 1), fmt(_pct(I["v1"], n), 1, True)),
            f"{pre}_pct_valido_novas": val(round(100 * _pct(I["vdep"], n), 1), fmt(_pct(I["vdep"], n), 1, True)),
            f"{pre}_pct_contingencia": val(round(100 * _pct(I["vcont"], n), 1), fmt(_pct(I["vcont"], n), 1, True)),
            f"{pre}_tentativas_media": val(media(I["tent"], 2), _media_dp(I["tent"], 2)),
            f"{pre}_tempo_roteiro_s": val(media(I["trot"], 1), _media_dp(I["trot"], 1)),
            f"{pre}_tempo_pagina_s": val(media(I["timg"], 1), _media_dp(I["timg"], 1)),
            f"{pre}_tentativas_rejeitadas": val(I["rejeitadas"], str(I["rejeitadas"])),
            f"{pre}_erros_provedor": val(I["erros_prov"], str(I["erros_prov"])),
            f"{pre}_erros_imagem": val(I["erros_img"], str(I["erros_img"])),
        })
        for c in CONDICOES:
            valores[f"{pre}_violacao_{c}"] = val(I["viol"][c], str(I["viol"][c]))
    for nome, ex in exemplos.items():
        if ex:
            d = ex["especificacao"]
            valores[f"{nome}_legenda"] = val(None, f"representação {d['representacao_visual']}; texto {d['texto']}; "
                                                   f"{d['numero_quadros']}; mediação {d['mediacao_adulto']}; "
                                                   f"restrições ativas: {', '.join(d['restricoes_ativas']) or 'nenhuma'}")
    estratos: dict[str, int] = {}
    for r in resultados:
        chave = f"{r.saida_preditiva['nivel_previsto']}|{r.saida_preditiva['decisao_cefc']}"
        estratos[chave] = estratos.get(chave, 0) + 1
    (destino / "valores.json").write_text(json.dumps({"provisorio": provisorio, "valores": valores},
                                                      ensure_ascii=False, indent=2), encoding="utf-8")
    with (destino / "historias.csv").open("w", encoding="utf-8", newline="") as f:
        w = None
        for _g, slug, res_k, _I in por_prov:
            for r in res_k:
                lin = {"provedor": slug, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                            for k, v in r.resumo().items()}}
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(lin))
                    w.writeheader()
                w.writerow(lin)

    # ---------------------------------------------------------------- manifesto
    manifesto = {
        "provisorio": provisorio,
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "comando": comando or comando_publico(sys.argv),
        "tempo_execucao_s": round(time.perf_counter() - t_inicio, 1),
        "codigo": {"protea_m": __version__, "python": platform.python_version(), "plataforma": platform.platform(),
                   "bibliotecas": _versoes()},
        "provedores": [{"slug": slug, "configuracao": g.cfg.publico(), "texto": g.ptxt.descricao(),
                        "imagem": g.pimg.descricao()} for g, slug, _r, _i in por_prov],
        "provedor_principal": slug0,
        "cenario": {"id": g0.cenario.id, "versao": g0.cenario.versao, "hash": g0.cenario.hash()},
        "idioma": g0.idioma.codigo,
        "entradas": {"predicoes": publico(predicoes), "predicoes_sha256": _sha(predicoes), "explicador": explicador,
                     "marsoch": publico(MARSOCH), "marsoch_sha256": _sha(MARSOCH)},
        "amostra": {"semente": semente_amostra, "n_por_estrato": n_por_estrato, "ids": ids, "estratos": estratos},
        "exemplos": exemplos,
        "regra_exemplos": "critérios (provedor principal): I–IV+EXPLICAR; V–VII+EXPLICAR; ABSTER; id escolhido pelo "
                          "autor em configs/exemplos_tese.yaml quando atende ao critério, senão o primeiro id",
    }
    (destino / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2, default=str),
                                            encoding="utf-8")
    return manifesto
