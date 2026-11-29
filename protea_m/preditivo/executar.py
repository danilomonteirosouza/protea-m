"""Orquestração retomável: etapa preditiva (CV aninhada), etapa CEFC, modelo de operação."""
from __future__ import annotations

import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from .dados import carregar_marsoch
from .particoes import particao_externa
from .progresso import Progresso, criar_logger, fmt_dur
from .protocolo import executar_modelo_dobra, ler_pickle, salvar_pickle

RAIZ_REPO = Path(__file__).resolve().parents[2]

# peso relativo (custo) por explicador, para o ETA e a ordem de execução
PESO_EXPLICADOR = {"kernel_shap_official": 10.0, "lime_official": 8.0, "permutation_local": 5.0,
                   "local_surrogate": 3.0, "occlusion": 1.0, "finite_difference": 1.0}


def ler_config(caminho: str | Path) -> dict:
    caminho = Path(caminho)
    if not caminho.is_absolute():
        caminho = RAIZ_REPO / caminho
    cfg = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    cfg["_arquivo"] = str(caminho)
    return cfg


def dir_saida(cfg: dict) -> Path:
    return RAIZ_REPO / cfg["saida"]


def caminho_dados(cfg: dict) -> Path:
    """Base MARSOCH: ``PROTEA_MARSOCH_CSV`` (ex.: /data no Code Ocean) ou o caminho da configuração.

    A variável muda só o local do arquivo, não o hash da configuração; a integridade é conferida pelo
    SHA-256 da base registrado no manifesto."""
    if os.environ.get("PROTEA_MARSOCH_CSV"):
        return Path(os.environ["PROTEA_MARSOCH_CSV"]).resolve()
    return (RAIZ_REPO / cfg["dados"]).resolve()


def ckpt_preditivo(cfg, modelo, k) -> Path:
    return dir_saida(cfg) / "checkpoints" / "preditivo" / f"{modelo}_k{k}.pkl"


def ckpt_cefc(cfg, explicador, k) -> Path:
    return dir_saida(cfg) / "checkpoints" / "cefc" / f"{explicador}_k{k}.pkl"


# ------------------------------ etapa preditiva --------------------------------

def etapa_preditiva(cfg: dict, logger) -> None:
    base = carregar_marsoch(caminho_dados(cfg))
    semente = int(cfg["semente"])
    tarefas = [(m, k) for k in range(1, int(cfg["k_out"]) + 1) for m in cfg["modelos"]]
    peso = {"elm": 10.0, "hist_gb": 6.0, "random_forest": 3.0}
    prog = Progresso(logger, "preditivo", {f"{m}_k{k}": peso.get(m, 1.0) for m, k in tarefas})
    for m, k in tarefas:
        if ckpt_preditivo(cfg, m, k).exists():
            prog.ja_feito(f"{m}_k{k}")
    for m, k in tarefas:
        alvo = ckpt_preditivo(cfg, m, k)
        if alvo.exists():
            continue
        part = particao_externa(base.dobra, base.y, k, int(cfg["k_in"]), semente)
        res = executar_modelo_dobra(m, base, part, cfg, semente, int(cfg.get("n_jobs", 1)), logger)
        res["particao"] = {"te": part.te, "fit": part.fit, "temp": part.temp, "cefc": part.cefc,
                           "internas": part.internas}
        salvar_pickle(res, alvo)
        prog.concluir(f"{m}_k{k}", f"| theta={res['theta']}")


# -------------------------------- etapa CEFC -----------------------------------

def _trabalhador_cefc(cfg: dict, explicador: str, k: int) -> tuple[str, int, float]:
    from protea_m.cefc.blocos import executar_bloco
    from protea_m.cefc.preditor import PreditorBinarioELM

    t0 = time.time()
    base = carregar_marsoch(caminho_dados(cfg))
    res = ler_pickle(ckpt_preditivo(cfg, "elm", k))
    part = res["particao"]
    mean, scale = res["scaler_mean"], res["scaler_scale"]

    def std(idx):
        return (base.X[idx] - mean) / scale
    backend = cfg["cefc"].get("backend", "numpy")
    pred = PreditorBinarioELM.de_checkpoint(res, backend=backend)
    logger = criar_logger(dir_saida(cfg) / "logs" / f"cefc_{explicador}_k{k}.log",
                          nome=f"cefc.{explicador}.{k}")
    b = (base.y >= 5).astype(int)
    out = executar_bloco(preditor=pred, X_ref=std(part["fit"]), X_cefc=std(part["cefc"]),
                         X_te=std(part["te"]), b_ref=b[part["fit"]], b_cefc=b[part["cefc"]],
                         b_te=b[part["te"]], explicador=explicador, cfg_cefc=cfg["cefc"],
                         semente=int(cfg["semente"]), dobra=k, logger=logger)
    out["idx_cefc"] = part["cefc"]
    out["idx_teste"] = part["te"]
    out["backend"] = backend
    salvar_pickle(out, ckpt_cefc(cfg, explicador, k))
    return explicador, k, time.time() - t0


def _init_trabalhador(threads: int) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads)


def etapa_cefc(cfg: dict, logger) -> None:
    explicadores = list(cfg["cefc"]["explicadores"])
    blocos = [(e, k) for e in explicadores for k in range(1, int(cfg["k_out"]) + 1)]
    blocos.sort(key=lambda t: -PESO_EXPLICADOR.get(t[0], 1.0))
    prog = Progresso(logger, "cefc", {f"{e}_k{k}": PESO_EXPLICADOR.get(e, 1.0) for e, k in blocos})
    pendentes = []
    for e, k in blocos:
        if ckpt_cefc(cfg, e, k).exists():
            prog.ja_feito(f"{e}_k{k}")
        else:
            pendentes.append((e, k))
    if not pendentes:
        logger.info("[cefc] todos os blocos já concluídos")
        return
    workers = max(1, min(int(cfg["cefc"].get("workers", 1)), len(pendentes)))
    threads = max(1, 20 // workers)
    logger.info(f"[cefc] {len(pendentes)} blocos pendentes, {workers} processos x {threads} threads")
    falhas = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_trabalhador,
                             initargs=(threads,)) as ex:
        fut = {ex.submit(_trabalhador_cefc, cfg, e, k): (e, k) for e, k in pendentes}
        for f in as_completed(fut):
            e, k = fut[f]
            try:
                _, _, seg = f.result()
                prog.concluir(f"{e}_k{k}", f"| bloco em {fmt_dur(seg)}")
            except Exception as err:  # noqa: BLE001 - registra e segue; a retomada refaz o bloco
                falhas.append((e, k))
                logger.error(f"[cefc] bloco {e}_k{k} falhou: {err}\n{traceback.format_exc()}")
    if falhas:
        raise RuntimeError(f"blocos com falha (retome a execução): {falhas}")


# ----------------------------- modelo de operação ------------------------------

def etapa_operacao(cfg: dict, logger, explicador_padrao: str | None = None) -> dict:
    from .operacao import construir_modelo_operacao
    base = carregar_marsoch(caminho_dados(cfg))
    return construir_modelo_operacao(cfg, base, logger, destino=dir_saida(cfg) / "modelo_operacao",
                                     explicador_padrao=explicador_padrao)


def logger_principal(cfg: dict):
    return criar_logger(dir_saida(cfg) / "logs" / f"execucao_{cfg.get('perfil', 'x')}.log")


def checar_ambiente_gpu() -> str:
    try:
        import torch
        return f"torch {torch.__version__}; cuda={torch.cuda.is_available()}"
    except ImportError as err:
        return f"torch indisponível ({type(err).__name__})"


def resumo_tempo(t0: float) -> str:
    return fmt_dur(time.time() - t0)


__all__ = [
    "etapa_cefc",
    "etapa_operacao",
    "etapa_preditiva",
    "ler_config",
    "logger_principal",
    "np",
]
