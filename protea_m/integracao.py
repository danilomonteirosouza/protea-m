"""Integração ponta a ponta: registro (MARSOCH ou formulário de coleta) → SaidaPreditiva → História Social.

Fontes da SaidaPreditiva (``--preditivo``):
- ``operacao``: modelo de operação congelado do módulo preditivo
  (``protea_m.preditivo.operacao.prever``; ``resultados_tese/preditivo/modelo_operacao/``);
- ``arquivo:<csv>``: predições já calculadas (``predicoes_teste.csv`` ou ``predicoes_protea.csv``);
- ``simulado``: adaptador que respeita o contrato sem modelo (testes e demonstração).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from .contratos import ABSTER, EXPLICAR, N_NIVEIS, SaidaPreditiva

COLUNAS_SAIDA = (["codigo_crianca", "nivel_previsto"] + [f"p{k}" for k in range(1, 8)]
                 + ["f_binaria", "pred_binaria", "decisao_cefc", "explicador", "top3", "versao_modelo"])


def ler_registros(caminho: str | Path) -> list[dict]:
    """Lê CSV da MARSOCH ou do formulário de coleta; ``id`` = coluna id ou codigo_crianca."""
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        regs = list(csv.DictReader(f))
    out = []
    for r in regs:
        r = {k: v for k, v in r.items() if k is not None}
        if not r.get("id"):
            r["id"] = r.get("codigo_crianca") or ""
        for k, v in list(r.items()):
            if isinstance(v, str) and v.strip().lstrip("-").replace(".", "", 1).isdigit():
                r[k] = float(v) if "." in v else int(v)
        out.append(r)
    return out


class PreditorSimulado:
    """Adaptador sem modelo: nível pela coluna ``nivel_matriz`` (se houver) e decisão determinística."""

    versao = "simulado-1.0"

    def __init__(self, decisao: str | None = None):
        self.decisao = decisao

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        saidas = []
        for r in registros:
            y = int(r.get("nivel_matriz") or r.get("nivel_atribuido") or 1)
            p = [0.02] * N_NIVEIS
            p[y - 1] = 1 - 0.02 * (N_NIVEIS - 1)
            f = sum(p[4:])
            h = int(hashlib.sha256(str(r["id"]).encode()).hexdigest(), 16)
            dec = self.decisao or (EXPLICAR if h % 2 else ABSTER)
            saidas.append(SaidaPreditiva(str(r["id"]), y, p, f, int(f >= 0.5), dec, "simulado", [], self.versao))
        return saidas


class PreditorOperacao:
    """Modelo de operação congelado do módulo preditivo (mesma interface no provisório e no definitivo)."""

    def __init__(self, diretorio: str | Path | None = None, explicador: str | None = None):
        self.diretorio, self.explicador = diretorio, explicador

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        from .preditivo.operacao import prever
        return prever(list(registros), self.diretorio, self.explicador)


class PreditorArquivo:
    """Predições de um CSV (colunas do contrato; ``decisao_<explicador>`` também é aceita)."""

    def __init__(self, caminho: str | Path, explicador: str | None = None, modelo: str = "elm"):
        self.caminho, self.explicador, self.modelo = Path(caminho), explicador, modelo
        with self.caminho.open(encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
        if linhas and "modelo" in linhas[0]:
            linhas = [l for l in linhas if l["modelo"] == modelo]
        self.linhas = {(l.get("id") or l.get("codigo_crianca")): l for l in linhas}

    def _decisao(self, l: dict) -> str | None:
        if l.get("decisao_cefc"):
            return l["decisao_cefc"]
        if self.explicador and l.get(f"decisao_{self.explicador}"):
            return l[f"decisao_{self.explicador}"]
        return None

    def saida(self, ident: str) -> SaidaPreditiva | None:
        l = self.linhas.get(ident)
        if l is None or self._decisao(l) not in (EXPLICAR, ABSTER):
            return None
        p = [float(l[f"p{k}"]) for k in range(1, 8)]
        soma = sum(p)
        p = [v / soma for v in p]
        f = sum(p[4:])
        top3 = json.loads(l["top3"]) if l.get("top3") else []
        return SaidaPreditiva(ident, int(l["nivel_previsto"]), p, f, int(f >= 0.5), self._decisao(l),
                              l.get("explicador") or self.explicador or "", top3,
                              l.get("versao_modelo") or f"arquivo:{self.caminho.name}")

    def prever(self, registros: Iterable[dict]) -> list[SaidaPreditiva]:
        out = []
        for r in registros:
            s = self.saida(str(r["id"]))
            if s is None:
                raise KeyError(f"sem predição com decisão para {r['id']} em {self.caminho}")
            out.append(s)
        return out


def criar_preditor(spec: str, explicador: str | None = None):
    if spec == "simulado":
        return PreditorSimulado()
    if spec == "operacao":
        return PreditorOperacao(explicador=explicador)
    if spec.startswith("operacao:"):
        return PreditorOperacao(spec.split(":", 1)[1], explicador)
    if spec.startswith("arquivo:"):
        return PreditorArquivo(spec.split(":", 1)[1], explicador)
    raise ValueError(f"--preditivo inválido: {spec} (use operacao, operacao:<dir>, arquivo:<csv> ou simulado)")


def salvar_predicoes(saidas: list[SaidaPreditiva], caminho: str | Path) -> Path:
    """CSV de predições para a validação clínica (``predicoes_protea.csv``)."""
    p = Path(caminho)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_SAIDA)
        w.writeheader()
        for s in saidas:
            w.writerow({"codigo_crianca": s.id, "nivel_previsto": s.nivel_previsto,
                        **{f"p{k + 1}": s.p_calibrada[k] for k in range(7)}, "f_binaria": s.f_binaria,
                        "pred_binaria": s.pred_binaria, "decisao_cefc": s.decisao_cefc, "explicador": s.explicador,
                        "top3": json.dumps(s.top3, ensure_ascii=False), "versao_modelo": s.versao_modelo})
    return p


def gerar_historias(registros: list[dict], preditor, destino: str | Path, gerador=None,
                    gerar_imagem: bool = True) -> list[dict]:
    """Fluxo completo por criança; cada história vai para ``destino/<id>/`` (JSON, PNG e κ)."""
    from .generativo.pipeline import Gerador
    g = gerador or Gerador()
    saidas = preditor.prever(registros)
    resumos = []
    for reg, s in zip(registros, saidas):
        res = g.roteirizar(s, reg)
        resumos.append((res, reg))
    if gerar_imagem:
        g.liberar_texto()
    out = []
    for res, _reg in resumos:
        pasta = Path(destino) / str(res.id)
        if gerar_imagem:
            g.ilustrar(res, pasta)
        else:
            from .generativo.especificacao import Especificacao
            from .generativo.pipeline import salvar
            res.arquivos = salvar(res, None, pasta, res.instrucao, Especificacao.de_dict(res.especificacao))
        out.append(res.resumo() | {"pasta": str(pasta)})
    return out


# =====================================================================================================
# Reprodução completa da tese com um comando (python -m protea_m reproduzir --provedor X --api-key K)
# =====================================================================================================
PADROES_REPRODUCAO = {
    # provedor de texto -> (modelo de texto, provedor de imagem, modelo de imagem)
    "openai": ("gpt-4o", "openai", "gpt-image-1"),
    "anthropic": ("claude-sonnet-5-5", "local", None),   # a Anthropic não gera imagens
    "ollama": ("qwen2.5:14b-instruct", "local", None),
    "openai_compatible": (None, "local", None),
    "offline": ("contingencia", "offline", None),
}
# modelos de comparação padrão (uma coluna a mais nas tabelas do generativo); --comparar/--sem-comparacao alteram
COMPARACAO_PADRAO = {
    "ollama": ["qwen2.5:7b-instruct"],
}


def mascarar(texto: str, segredos: Iterable[str]) -> str:
    out = str(texto)
    for s in segredos:
        if s and len(s) >= 4:
            out = out.replace(s, "***")
    return out


def argv_mascarado(argv: list[str], segredos: Iterable[str]) -> list[str]:
    out, esconder = [], False
    for a in argv:
        if esconder:
            out.append("***")
            esconder = False
            continue
        if a in ("--api-key", "--chave"):
            esconder = True
        elif a.startswith("--api-key="):
            a = "--api-key=***"
        out.append(mascarar(a, segredos))
    return out


def imagem_local_disponivel() -> tuple[bool, str]:
    """diffusers + GPU CUDA disponíveis? (senão, o renderizador offline é usado)."""
    try:
        import importlib.util
        if importlib.util.find_spec("diffusers") is None:
            return False, "diffusers não instalado"
        import torch
        if not torch.cuda.is_available():
            return False, "sem GPU CUDA"
        return True, "diffusers com GPU CUDA"
    except Exception as e:  # pragma: no cover - ambiente sem torch
        return False, f"torch indisponível ({type(e).__name__})"


def escolher_provedores(provedor: str, api_key: str | None, modelo: str | None = None, base_url: str | None = None,
                        provedor_imagem: str | None = None, modelo_imagem: str | None = None) -> tuple[dict, str]:
    """Variáveis PROTEA_* para o provedor escolhido e o motivo da escolha da imagem."""
    if provedor not in PADROES_REPRODUCAO:
        raise ValueError(f"--provedor inválido: {provedor}; use {sorted(PADROES_REPRODUCAO)}")
    mod_txt, prov_img, mod_img = PADROES_REPRODUCAO[provedor]
    sob = {"PROTEA_LLM_PROVIDER": provedor, "PROTEA_LLM_MODEL": modelo or mod_txt,
           "PROTEA_LLM_BASE_URL": base_url, "PROTEA_LLM_API_KEY": api_key}
    if provedor == "openai_compatible" and not (base_url and (modelo or mod_txt)):
        raise ValueError("openai_compatible exige --base-url e --modelo")
    motivo = ""
    if provedor_imagem:
        prov_img, motivo = provedor_imagem, "escolhido em --provedor-imagem"
        mod_img = None if provedor_imagem != PADROES_REPRODUCAO[provedor][1] else mod_img
    if prov_img == "local":
        ok, por = imagem_local_disponivel()
        prov_img = "diffusers" if ok else "offline"
        prefixo = f"{provedor} sem geração de imagem própria: " if provedor == "anthropic" else ""
        motivo = prefixo + (f"imagem local ({por})" if ok else f"renderizador offline ({por})")
    elif not motivo:
        motivo = f"imagem pelo provedor {prov_img}"
    sob["PROTEA_IMG_PROVIDER"] = prov_img
    if modelo_imagem or mod_img:
        sob["PROTEA_IMG_MODEL"] = modelo_imagem or mod_img
    if prov_img in ("openai", "openai_compatible"):
        sob["PROTEA_IMG_API_KEY"] = api_key
        if prov_img == "openai_compatible" or base_url:
            sob["PROTEA_IMG_BASE_URL"] = base_url
    return {k: v for k, v in sob.items() if v not in (None, "")}, motivo


def _sha_arquivo(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _commit_git(raiz: Path) -> str | None:
    import subprocess
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=raiz, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def _rodada_em_andamento(diretorio: Path, minutos: float = 10.0) -> bool:
    """Heurística: logs/checkpoints alterados há menos de ``minutos`` indicam outra rodada ativa."""
    import time as _t
    if not diretorio.exists():
        return False
    recentes = [p for sub in ("logs", "checkpoints") for p in (diretorio / sub).rglob("*") if p.is_file()]
    return any(_t.time() - p.stat().st_mtime < minutos * 60 for p in recentes)


def etapa_preditiva_reproducao(config: str | Path, refazer: bool = False, ignorar_trava: bool = False,
                               log=print) -> dict:
    """Roda (ou reutiliza) a rodada preditiva pela API do módulo preditivo (retomável por checkpoints)."""
    import shutil
    from datetime import datetime

    from .preditivo import api as papi
    from .preditivo.executar import ler_config
    st = papi.estado(config)
    out = Path(st["caminhos"]["diretorio"])
    reutilizado = False
    if refazer and out.exists():
        bkp = out.with_name(f"{out.name}_backup_{datetime.now():%Y%m%d_%H%M%S}")
        log(f"[preditivo] --refazer-preditivo: resultados anteriores movidos para {bkp}")
        shutil.move(str(out), str(bkp))
        st = papi.estado(config)
    if st["concluida"] and not refazer:
        reutilizado = True
        log(f"[preditivo] concluído com o mesmo config_hash ({st['config_hash'][:12]}): resultados reutilizados")
    else:
        if not ignorar_trava and _rodada_em_andamento(out):
            raise RuntimeError(f"rodada preditiva parece em andamento em {out} (arquivos alterados há < 10 min); "
                               "aguarde o término ou use --ignorar-trava")
        log("[preditivo] executando/retomando a rodada (checkpoints) e a exportação")
        papi.executar(config)
        st = papi.estado(config)
    return {"estado": st, "reutilizado": reutilizado, "perfil": ler_config(config).get("perfil"),
            "diretorio": str(out)}


def reproduzir(provedor: str, api_key: str | None = None, *, modelo: str | None = None, base_url: str | None = None,
               provedor_imagem: str | None = None, modelo_imagem: str | None = None,
               config_preditivo: str | Path = "configs/preditivo_full.yaml", refazer_preditivo: bool = False,
               n_por_estrato: int = 3, semente_amostra: int = 20261128, saida: str | Path | None = None,
               mapa: str | Path | None = None, ignorar_trava: bool = False, etapa_preditiva=None,
               comparar: list[str] | None = None, log=print) -> tuple[int, dict]:
    """Executa o experimento inteiro e devolve (código de saída, manifesto consolidado).

    Códigos: 0 = tudo gerado e conferido; 1 = conferência encontrou problemas; 2 = erro de execução.
    """
    import os
    import platform
    import sys
    import time
    from datetime import datetime, timezone

    from . import __version__
    from .caminhos import comando_publico, publico
    from .generativo.config import carregar_config
    from .generativo.experimento import executar as executar_experimento
    from .generativo.pipeline import Gerador
    from .generativo.placeholders import gerar_relatorio
    from .generativo.verificar import verificar as verificar_gen

    raiz = Path(__file__).resolve().parents[1]
    saida = Path(saida) if saida else raiz / "resultados_tese"
    chave = api_key or os.environ.get("PROTEA_LLM_API_KEY") or ""
    segredos = [chave]
    argv_original = list(sys.argv)
    sys.argv = argv_mascarado(sys.argv, segredos)  # os manifestos registram sys.argv: já sem a chave
    tempos: dict[str, float] = {}
    problemas: list[str] = []
    try:
        env_chave = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(provedor)
        if env_chave and not (chave or os.environ.get(env_chave)):
            raise ValueError(f"o provedor {provedor} exige --api-key (ou PROTEA_LLM_API_KEY / {env_chave})")
        sob, motivo_img = escolher_provedores(provedor, chave, modelo, base_url, provedor_imagem, modelo_imagem)
        sob["PROTEA_SEED"] = os.environ.get("PROTEA_SEED") or "20261128"
        g = Gerador(carregar_config(sobrescrever=sob))
        log(f"[provedores] texto: {g.ptxt.nome} {g.ptxt.modelo}; imagem: {g.pimg.nome} {g.pimg.modelo} ({motivo_img})")
        # modelos de comparação (mesmo provedor e mesma imagem; uma coluna por modelo nas tabelas)
        if comparar is None:
            comparar = list(COMPARACAO_PADRAO.get(provedor, []))
        geradores = [g]
        for m in comparar:
            if not m or m == g.ptxt.modelo:
                continue
            sob_c, _ = escolher_provedores(provedor, chave, m, base_url, provedor_imagem, modelo_imagem)
            sob_c["PROTEA_SEED"] = sob["PROTEA_SEED"]
            gc = Gerador(carregar_config(sobrescrever=sob_c))
            geradores.append(gc)
            log(f"[provedores] comparação: {gc.ptxt.nome} {gc.ptxt.modelo}")
        # 1-2. preditivo: rodada + exportação (reutilizada quando concluída com o mesmo config_hash)
        t0 = time.perf_counter()
        pred = (etapa_preditiva or etapa_preditiva_reproducao)(config_preditivo, refazer_preditivo, ignorar_trava, log)
        tempos["preditivo_s"] = round(time.perf_counter() - t0, 1)
        dir_pred = Path(pred["diretorio"])
        predicoes = dir_pred / "predicoes_teste.csv"
        definitivo = pred.get("perfil") == "full"
        # 3-4. generativo: experimento + exportação (tabelas, figuras, exemplos, valores e manifesto)
        t0 = time.perf_counter()
        dir_gen = saida / "generativo"
        executar_experimento(predicoes, None, n_por_estrato, semente_amostra, dir_gen, geradores,
                             provisorio=not definitivo, comando=comando_publico(sys.argv))
        tempos["generativo_s"] = round(time.perf_counter() - t0, 1)
        # 5. conferências automáticas das saídas exigidas
        try:
            from .preditivo.verificar import verificar as verificar_pred
            pp = verificar_pred(dir_pred, completo=definitivo)
            problemas += [f"preditivo: {p}" for p in pp if definitivo or p.startswith("falta")]
        except Exception as e:
            problemas.append(f"preditivo: conferência falhou ({type(e).__name__}: {e})")
        problemas += [f"generativo: {p}" for p in verificar_gen(dir_gen)]
        # 6. relatório de placeholders (ajuda a substituição manual; não altera a tese)
        if not mapa:  # mapa da tese: cópia de trabalho local ou a versionada em configs/
            local = raiz.parents[1] / "coordenacao" / "MAPA_PLACEHOLDERS.yaml"
            mapa = local if local.exists() else raiz / "configs" / "mapa_placeholders.yaml"
        mapa = Path(mapa)
        rel = gerar_relatorio(mapa, {"preditivo": dir_pred, "generativo": dir_gen, "clinico": saida / "clinico"},
                              saida / "RELATORIO_PLACEHOLDERS.md")
        # 7. manifesto consolidado
        man_pred, man_gen = dir_pred / "manifesto.json", dir_gen / "manifesto.json"
        manifesto = {
            "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "comando": comando_publico(sys.argv),
            "codigo": {"protea_m": __version__, "git_commit": _commit_git(raiz), "python": platform.python_version(),
                       "plataforma": platform.platform()},
            "provedor": {"escolhido": provedor, "texto": g.ptxt.descricao(), "imagem": g.pimg.descricao(),
                         "comparacao": [x.ptxt.descricao() for x in geradores[1:]],
                         "escolha_imagem": motivo_img,
                         "api_key": "fornecida (mascarada)" if chave else "não fornecida"},
            "sementes": {"geracao": int(sob["PROTEA_SEED"]), "amostra": semente_amostra,
                         "n_por_estrato": n_por_estrato, "max_tentativas_R": g.cfg.max_tentativas},
            "preditivo": {"config": publico(config_preditivo), "config_hash": pred["estado"].get("config_hash"),
                          "perfil": pred.get("perfil"), "reutilizado": pred.get("reutilizado"),
                          "diretorio": publico(dir_pred), "manifesto_sha256": _sha_arquivo(man_pred),
                          "predicoes_sha256": _sha_arquivo(predicoes)},
            "generativo": {"diretorio": publico(dir_gen), "manifesto_sha256": _sha_arquivo(man_gen),
                           "provisorio": not definitivo},
            "placeholders": rel,
            "tempos_s": tempos,
            "verificacao": {"ok": not problemas, "problemas": problemas},
        }
        texto = json.dumps(manifesto, ensure_ascii=False, indent=2, default=str)
        if chave and chave in texto:  # salvaguarda: a chave nunca vai para o disco
            raise RuntimeError("a chave de API apareceria no manifesto; gravação abortada")
        saida.mkdir(parents=True, exist_ok=True)
        (saida / "manifesto.json").write_text(texto, encoding="utf-8")
        for p in problemas:
            log(f"[conferência] {p}")
        situacao = "OK" if not problemas else f"{len(problemas)} problema(s)"
        log(f"[fim] {situacao}; manifesto consolidado em {saida / 'manifesto.json'}")
        return (0 if not problemas else 1), manifesto
    except Exception as e:
        log(f"[erro] {mascarar(f'{type(e).__name__}: {e}', segredos)}")
        return 2, {"erro": mascarar(str(e), segredos)}
    finally:
        sys.argv = argv_original
