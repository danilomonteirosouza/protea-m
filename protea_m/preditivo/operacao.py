"""Modelo de operação do PROTEA-M (parágrafo "Modelo de operação" da Metodologia).

O procedimento da validação cruzada aninhada é repetido uma vez com a base completa no papel de
treino externo: seleção de theta* por K_in = 3 dobras internas; divisão da base em ajuste (80%),
temperatura (4%) e papéis do CEFC (16%); o ensemble, a padronização, a temperatura, o estimador de
risco e o limiar certificados são congelados e identificados por versão.

Uso pelo módulo generativo::

    from protea_m.preditivo.operacao import prever
    saidas = prever(registros)          # registros: list[dict] com as 83 colunas do codebook (+ "id")
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from protea_m.contratos import ABSTER, EXPLICAR, SaidaPreditiva

from .dados import VARIAVEIS_ENTRADA, BaseMarsoch, matriz_de_registros
from .particoes import particao_operacao
from .protocolo import ajustar_final, escolher, selecionar_elm

RAIZ_REPO = Path(__file__).resolve().parents[2]
DIRETORIO_PADRAO = RAIZ_REPO / "resultados_tese" / "preditivo" / "modelo_operacao"


def _sha(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def escolher_explicador_operacao(cefc_meta: dict, pedido: str | None,
                                 arquivo_adotado: Path | None = None) -> tuple[str, str]:
    """Explicador do modelo de operação.

    Com ``pedido`` explícito (diferente de ``auto``), usa-o. Com ``auto``, reaplica a regra pré-definida
    da Metodologia aos explicadores certificados na calibração do modelo de operação: maior cobertura
    (aceitos na calibração de certificação, ``n``) e, no empate, menor limite superior ``U``. Sem nenhum
    certificado, mantém o explicador adotado na validação cruzada, e o CEFC retém todas as explicações.
    """
    if pedido not in (None, "auto"):
        return pedido, "informado explicitamente"
    certificados = sorted((e for e, m in cefc_meta.items() if m.get("certificado")),
                          key=lambda e: (-int(cefc_meta[e]["n"]), float(cefc_meta[e]["U"]), e))
    if certificados:
        return certificados[0], ("regra reaplicada na calibração de operação: maior cobertura entre os "
                                 "certificados; empate -> menor U")
    adotado = None
    if arquivo_adotado is not None and Path(arquivo_adotado).exists():
        adotado = json.loads(Path(arquivo_adotado).read_text(encoding="utf-8"))["explicador"]
    escolhido = adotado or sorted(cefc_meta)[0]
    return escolhido, "nenhum explicador certificado na operação: CEFC retém todas as explicações"


def construir_modelo_operacao(cfg: dict, base: BaseMarsoch, logger, destino: Path | None = None,
                              explicadores: list[str] | None = None,
                              explicador_padrao: str | None = None) -> dict:
    destino = Path(destino or DIRETORIO_PADRAO)
    destino.mkdir(parents=True, exist_ok=True)
    semente = int(cfg["semente"])
    t0 = time.time()
    part = particao_operacao(base.y, int(cfg["k_in"]), semente)
    logger.info(f"[operacao] D_fit={len(part.fit)} D_temp={len(part.temp)} D_cefc={len(part.cefc)}")
    from .protocolo import ler_pickle, salvar_pickle
    ck = destino.parent / "checkpoints" / f"operacao_{cfg.get('perfil', 'x')}"
    if (ck / "elm.pkl").exists():
        tabela, res = ler_pickle(ck / "elm.pkl")
        logger.info("[operacao] ELM retomada do checkpoint")
    else:
        tabela = selecionar_elm(base, part, cfg, semente, int(cfg.get("n_jobs", 1)))
        res = ajustar_final("elm", base, part, cfg, escolher(tabela), semente)
        salvar_pickle((tabela, res), ck / "elm.pkl")
    theta = res["theta"]
    logger.info(f"[operacao] theta*={theta} T*={res['elm_meta']['T']}")
    mean, scale = res["scaler_mean"], res["scaler_scale"]
    X_ref = (base.X[part.fit] - mean) / scale
    X_cefc = (base.X[part.cefc] - mean) / scale
    a = res["elm_arrays"]
    np.savez_compressed(destino / "elm.npz", W=a["W"], b=a["b"], B=a["B"], scaler_mean=mean,
                        scaler_scale=scale, referencia=X_ref)
    explicadores = list(explicadores or cfg["operacao"]["explicadores"])
    backend = cfg["cefc"].get("backend", "numpy")
    pendentes = [e for e in explicadores if not (ck / f"cefc_{e}.pkl").exists()]
    if pendentes:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        workers = max(1, min(int(cfg["cefc"].get("workers", 1)), len(pendentes)))
        logger.info(f"[operacao] calibrando CEFC: {pendentes} ({workers} processos, backend {backend})")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut = {ex.submit(_calibrar_um, res, X_ref, X_cefc, e, cfg, backend,
                             str(destino.parent / "logs" / f"operacao_{e}.log"), str(ck)): e
                   for e in pendentes}
            for f in as_completed(fut):
                f.result()
                logger.info(f"[operacao] CEFC {fut[f]} concluído")
    cefc_meta = {}
    for e in explicadores:
        cal = dict(ler_pickle(ck / f"cefc_{e}.pkl"))
        joblib.dump({"estimador": cal.pop("estimador"), "calibrador": cal.pop("calibrador")},
                    destino / f"cefc_{e}.joblib")
        cal["backend_calibracao"] = backend
        cefc_meta[e] = cal
        logger.info(f"[operacao] CEFC {e}: certificado={cal['certificado']} t*={cal['limiar']:.4f} "
                    f"U={cal['U']:.4f} n={cal['n']} k={cal['k']}")
    for velho in destino.glob("cefc_*.joblib"):
        if velho.stem[5:] not in explicadores:
            velho.unlink()
    arquivos = sorted(destino.glob("elm.npz")) + sorted(destino.glob("cefc_*.joblib"))
    padrao, regra_explicador = escolher_explicador_operacao(
        cefc_meta, explicador_padrao or cfg["operacao"].get("explicador"),
        destino.parent / "cefc_explicador_adotado.json")
    if padrao not in explicadores:
        raise ValueError(f"explicador {padrao} não está entre os calibrados: {explicadores}")
    logger.info(f"[operacao] explicador do modelo de operação: {padrao} ({regra_explicador})")
    # Versão determinística: conteúdo numérico do modelo (não os bytes do zip, que têm data/hora).
    h = hashlib.sha256()
    for nome in ("W", "b", "B"):
        h.update(np.ascontiguousarray(a[nome], dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(mean, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(scale, dtype=np.float64).tobytes())
    h.update(json.dumps({"theta": theta, "T": res["elm_meta"]["T"], "explicador_padrao": padrao,
                         "cefc": {e: {k: cefc_meta[e][k] for k in ("limiar", "certificado", "U", "n", "k")}
                                  for e in sorted(cefc_meta)}}, sort_keys=True, default=str).encode())
    perfil = str(cfg.get("perfil", ""))
    versao = ("protea-m-preditivo-" + ("provisorio-" if perfil != "full" else "") + h.hexdigest()[:12])
    meta = {
        "versao": versao,
        "provisorio": perfil != "full",
        "perfil_config": perfil,
        "config_hash": _hash_config(cfg),
        "criado_em": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "dados_sha256": base.sha256,
        "semente": semente,
        "variaveis": VARIAVEIS_ENTRADA,
        "particoes": {"fit": len(part.fit), "temp": len(part.temp),
                      "cefc": len(part.cefc)},
        "theta": theta,
        "elm": res["elm_meta"],
        "kappa_w_interno": max(r["kappa_w_interno"] for r in tabela),
        "explicador_padrao": padrao,
        "regra_explicador": regra_explicador,
        "cefc": cefc_meta,
        "alpha": float(cfg["cefc"].get("alpha", 0.15)),
        "delta": float(cfg["cefc"].get("delta", 0.05)),
        "arquivos_sha256": {f.name: _sha(f) for f in arquivos},
        "segundos": time.time() - t0,
    }
    (destino / "modelo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _CACHE.clear()
    return meta


def _hash_config(cfg: dict) -> str:
    from .api import hash_config
    return hash_config(cfg)


def _calibrar_um(res, X_ref, X_cefc, e, cfg, backend, log, ck):
    from protea_m.cefc.blocos import calibrar_operacao
    from protea_m.cefc.preditor import PreditorBinarioELM

    from .progresso import criar_logger
    from .protocolo import salvar_pickle
    pred = PreditorBinarioELM.de_checkpoint(res, backend=backend)
    lg = criar_logger(Path(log), nome=f"operacao.{e}")
    cal = calibrar_operacao(preditor=pred, X_ref=X_ref, X_cefc=X_cefc, explicador=e, cfg_cefc=cfg["cefc"],
                            semente=int(cfg["semente"]), logger=lg)
    salvar_pickle(cal, Path(ck) / f"cefc_{e}.pkl")
    return e


# ------------------------------- inferência -----------------------------------

_CACHE: dict = {}


def carregar(diretorio: Path | str | None = None) -> dict:
    from protea_m.cefc.preditor import PreditorBinarioELM

    d = Path(diretorio or DIRETORIO_PADRAO)
    chave = str(d.resolve())
    if chave in _CACHE:
        return _CACHE[chave]
    meta = json.loads((d / "modelo.json").read_text(encoding="utf-8"))
    for nome, sha in meta["arquivos_sha256"].items():
        if _sha(d / nome) != sha:
            raise RuntimeError(f"arquivo do modelo de operação alterado: {nome}")
    z = np.load(d / "elm.npz")
    em = meta["elm"]
    pred = PreditorBinarioELM(z["W"], z["b"], z["B"], em["ativ"], em["T"], backend="numpy")
    modelo = {"meta": meta, "pred": pred, "mean": z["scaler_mean"], "scale": z["scaler_scale"],
              "ref": z["referencia"], "cefc": {}}
    for e in meta["cefc"]:
        modelo["cefc"][e] = joblib.load(d / f"cefc_{e}.joblib")
    _CACHE[chave] = modelo
    return modelo


def prever(registros: list[dict], diretorio: Path | str | None = None,
           explicador: str | None = None) -> list[SaidaPreditiva]:
    """Nível previsto, distribuição calibrada, predição binária e decisão do CEFC por criança."""
    from dependable_xai.explainers import build_explainer
    from dependable_xai.rng_utils import stable_rng
    from dependable_xai.signals import DefaultSignalExtractor

    m = carregar(diretorio)
    meta = m["meta"]
    e = explicador or meta["explicador_padrao"]
    if e not in m["cefc"]:
        raise ValueError(f"explicador {e} não calibrado no modelo de operação: {list(m['cefc'])}")
    info = meta["cefc"][e]
    risco = m["cefc"][e]
    X = (matriz_de_registros(registros) - m["mean"]) / m["scale"]
    P = m["pred"].proba7(X)
    explainer = build_explainer(e, None)
    sinais = DefaultSignalExtractor()
    params = info["parametros_explicador"]
    saidas = []
    for i, (reg, x) in enumerate(zip(registros, X)):
        ident = str(reg.get("id", i))
        rng = stable_rng("operacao", meta["versao"], e, ident)
        expl = explainer.explain(m["pred"], x, m["ref"], rng, **params)
        z = sinais.extract(m["pred"], explainer, x, expl, m["ref"], rng)
        r = float(risco["calibrador"].calibrate(risco["estimador"].predict_risk(z[None, :]))[0])
        aceita = bool(info["certificado"]) and r <= float(info["limiar"])
        p = P[i] / P[i].sum()
        f = float(p[4:7].sum())
        top3 = []
        if aceita:
            ordem = np.argsort(-np.abs(expl.values))[:3]
            top3 = [{"variavel": VARIAVEIS_ENTRADA[j], "atribuicao": float(expl.values[j])} for j in ordem]
        saidas.append(SaidaPreditiva(
            id=ident, nivel_previsto=int(np.argmax(p) + 1), p_calibrada=[float(v) for v in p],
            f_binaria=f, pred_binaria=int(f >= 0.5), decisao_cefc=EXPLICAR if aceita else ABSTER,
            explicador=e, top3=top3, versao_modelo=meta["versao"]))
    return saidas
