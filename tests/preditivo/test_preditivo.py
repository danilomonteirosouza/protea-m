"""Testes unitários do módulo preditivo (equações, partições, temperatura, reprodutibilidade)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from protea_m.preditivo import elm as E
from protea_m.preditivo.comparadores import FrankHall, RegraPROC
from protea_m.preditivo.dados import (
    BLOCOS,
    CAMINHO_PADRAO,
    TAMANHOS_BLOCOS,
    VARIAVEIS_ENTRADA,
    carregar_marsoch,
    nivel_regra_proc,
)
from protea_m.preditivo.metricas import ece, metricas_binarias, metricas_ordinais
from protea_m.preditivo.particoes import particao_externa, particao_operacao


@pytest.fixture(scope="module")
def base():
    if not CAMINHO_PADRAO.exists():
        pytest.skip("base MARSOCH ausente (defina PROTEA_MARSOCH_CSV)")
    return carregar_marsoch()


def test_vetor_83_na_ordem_dos_blocos(base):
    assert len(VARIAVEIS_ENTRADA) == 83
    assert [len(c) for _, c in BLOCOS] == [2, 5, 7, 5, 38, 6, 3, 8, 9]
    assert sum(TAMANHOS_BLOCOS.values()) == 83
    cols = list(pd.read_csv(CAMINHO_PADRAO, nrows=1).columns)
    assert cols[1:84] == VARIAVEIS_ENTRADA  # mesma ordem do codebook
    proibidas = {"proc_expressiva", "proc_compreensao", "proc_cognitivo", "proc_total",
                 "nivel_matriz", "alvo_binario", "canal_comunicacao", "fold", "id",
                 "subconjunto_binario"}
    assert not proibidas & set(VARIAVEIS_ENTRADA)
    assert not any(c.startswith("hs_") for c in VARIAVEIS_ENTRADA)
    assert base.X.shape == (3500, 83)


def test_regra_proc_faixas(base):
    assert list(nivel_regra_proc(np.array([0, 20, 21, 40, 41, 60, 61, 80, 81, 100, 101, 120, 121, 200]))) \
        == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
    conc = np.mean(nivel_regra_proc(base.proc_total) == base.y)
    assert abs(conc - 0.735) < 0.001  # 73,5% (Seção de verificação da MARSOCH)
    P = RegraPROC().proba(base.proc_total[:10])
    assert np.allclose(P.sum(1), 1)


def test_label_smoothing():
    Y = E.one_hot(np.array([1, 3, 7]))
    Ys = E.suavizar(Y, 0.1)
    assert np.allclose(Ys[0, 0], 1 - 0.1 + 0.1 / 7) and np.allclose(Ys[0, 1], 0.1 / 7)
    assert np.allclose(Ys.sum(1), 1)


def test_ridge_forma_fechada():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 83))
    y = rng.integers(1, 8, 200)
    m = E.ELM(64, "relu", 0.5, 7).fit(X, E.suavizar(E.one_hot(y), 0.1))
    H = m.oculta(X)
    Yt = E.suavizar(E.one_hot(y), 0.1)
    B = np.linalg.inv(H.T @ H + 0.5 * np.eye(64)) @ H.T @ Yt
    assert np.allclose(m.B, B, atol=1e-8)
    # o B* minimiza a função objetivo ridge (Eq. ridge_obj): gradiente nulo
    grad = 2 * H.T @ (H @ m.B - Yt) + 2 * 0.5 * m.B
    assert np.abs(grad).max() < 1e-7


@pytest.mark.parametrize("ativ", E.ATIVACOES)
def test_busca_espectral_igual_a_forma_fechada(ativ):
    rng = np.random.default_rng(1)
    Xtr = rng.normal(size=(150, 83))
    ytr = rng.integers(1, 8, 150)
    Xva = rng.normal(size=(40, 83))
    out = E.probas_grade(Xtr, ytr, Xva, 32, ativ, [0.1, 10.0], [0.0, 0.2], 3, 99)
    for i, lam in enumerate([0.1, 10.0]):
        for j, eps in enumerate([0.0, 0.2]):
            ens = E.EnsembleELM(32, ativ, lam, 3, eps, 99).fit(Xtr, ytr)
            assert np.allclose(out[i, j].mean(0), ens.proba_nao_calibrada(Xva), atol=1e-7)


def test_ensemble_media_e_logits():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 83))
    y = rng.integers(1, 8, 100)
    ens = E.EnsembleELM(32, "swish", 1.0, 4, 0.05, 3).fit(X, y)
    P = np.mean([m.predict_proba(X) for m in ens.membros], axis=0)
    assert np.allclose(ens.proba_nao_calibrada(X), P)
    assert np.allclose(E.softmax(ens.logits(X)), P)  # softmax(log p) = p (T = 1)


def test_temperatura_nao_muda_argmax():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 83))
    y = rng.integers(1, 8, 300)
    ens = E.EnsembleELM(64, "relu", 1.0, 5, 0.1, 4).fit(X, y)
    base_arg = ens.predict(X)
    for T in [0.05, 0.3, 1.0, 2.5, 9.0]:
        ens.T = T
        assert np.array_equal(ens.predict(X), base_arg)
    info = ens.calibrar_temperatura(X[:50], y[:50], np.arange(0.01, 10.0, 0.01))
    grade = np.arange(0.01, 10.0, 0.01)
    z = ens.logits(X[:50])
    assert info["nll_temp"] <= min(E.nll(z, y[:50], float(t)) for t in grade) + 1e-9


def test_reprodutibilidade_por_semente():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 83))
    y = rng.integers(1, 8, 120)
    a = E.EnsembleELM(32, "elu", 1.0, 3, 0.1, 11).fit(X, y).proba_nao_calibrada(X)
    b = E.EnsembleELM(32, "elu", 1.0, 3, 0.1, 11).fit(X, y).proba_nao_calibrada(X)
    c = E.EnsembleELM(32, "elu", 1.0, 3, 0.1, 12).fit(X, y).proba_nao_calibrada(X)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_particoes_disjuntas_e_tamanhos(base):
    vistos = []
    for k in range(1, 6):
        p = particao_externa(base.dobra, base.y, k, 3, 20261128)
        assert (len(p.te), len(p.tr), len(p.fit), len(p.temp), len(p.cefc)) == (700, 2800, 2240, 112, 448)
        assert np.all(np.bincount(base.y[p.te])[1:] == 100)
        assert np.all(np.bincount(base.y[p.temp])[1:] == 16)
        assert np.all(np.bincount(base.y[p.cefc])[1:] == 64)
        assert np.all(base.dobra[p.te] == k) and np.all(base.dobra[p.tr] != k)
        assert sum(len(b) for _, b in p.internas) == 2800
        vistos.append(p.te)
        # reprodutível
        q = particao_externa(base.dobra, base.y, k, 3, 20261128)
        assert np.array_equal(p.fit, q.fit) and np.array_equal(p.cefc, q.cefc)
    todos = np.concatenate(vistos)
    assert len(todos) == 3500 and len(np.unique(todos)) == 3500  # cada registro testado uma vez
    op = particao_operacao(base.y, 3, 20261128)
    assert (len(op.fit), len(op.temp), len(op.cefc)) == (2800, 140, 560)


def test_padronizacao_sem_vazamento(base):
    from protea_m.preditivo.protocolo import ajustar_final
    cfg = {"temperatura": {"min": 0.5, "max": 2.0, "passo": 0.5}, "custo": {"repeticoes_inferencia": 1},
           "grades": {"elm": {}}}
    p = particao_externa(base.dobra, base.y, 2, 3, 1)
    r = ajustar_final("elm", base, p, cfg, {"L": 32, "ativ": "relu", "lam": 1.0, "M": 2, "eps": 0.1}, 1)
    sc = StandardScaler().fit(base.X[p.fit])
    assert np.allclose(r["scaler_mean"], sc.mean_) and np.allclose(r["scaler_scale"], sc.scale_)
    assert not np.allclose(r["scaler_mean"], StandardScaler().fit(base.X[p.tr]).mean_)


def test_frank_hall_distribuicao():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 5))
    y = np.clip((X[:, 0] * 2 + 4).round().astype(int), 1, 7)
    P = FrankHall(1.0).fit(X, y).proba(X)
    assert np.allclose(P.sum(1), 1) and (P >= 0).all()


def test_metricas_basicas():
    y = np.array([1, 2, 3, 4, 5, 6, 7])
    P = E.one_hot(y) * 0.9 + 0.1 / 7
    m = metricas_ordinais(y, P)
    assert m["acuracia"] == 1 and m["kappa_w"] == pytest.approx(1) and m["mae"] == 0
    assert ece(np.array([0.8, 0.8]), np.array([1, 0])) == pytest.approx(0.3)
    mb = metricas_binarias(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.6, 0.4]))
    assert mb["acuracia"] == 1 and mb["roc_auc"] == 1


def test_preditor_binario_f():
    pytest.importorskip("dependable_xai")
    from protea_m.cefc.preditor import PreditorBinarioELM
    rng = np.random.default_rng(6)
    X = rng.normal(size=(80, 83))
    y = rng.integers(1, 8, 80)
    ens = E.EnsembleELM(32, "selu", 1.0, 3, 0.1, 5).fit(X, y)
    ens.T = 0.7
    a = ens.para_arrays()
    pred = PreditorBinarioELM(a["W"], a["b"], a["B"], "selu", 0.7, lote=17)
    P = ens.predict_proba(X)
    assert np.allclose(pred.proba7(X), P)
    assert np.allclose(pred.predict_proba(X)[:, 1], P[:, 4:].sum(1))


def test_explicador_operacao_reaplica_regra_aos_certificados(tmp_path):
    import json

    from protea_m.preditivo.operacao import escolher_explicador_operacao
    meta = {"finite_difference": {"certificado": False, "n": 0, "U": 1.0},
            "lime_official": {"certificado": True, "n": 57, "U": 0.08},
            "occlusion": {"certificado": True, "n": 57, "U": 0.05},
            "kernel_shap_official": {"certificado": True, "n": 20, "U": 0.01}}
    adot = tmp_path / "cefc_explicador_adotado.json"
    adot.write_text(json.dumps({"explicador": "finite_difference"}), encoding="utf-8")
    # maior cobertura (n) entre os certificados; empate -> menor U
    assert escolher_explicador_operacao(meta, "auto", adot)[0] == "occlusion"
    assert escolher_explicador_operacao(meta, None, adot)[0] == "occlusion"
    # explicador explícito prevalece
    assert escolher_explicador_operacao(meta, "lime_official", adot) == ("lime_official", "informado explicitamente")
    # nenhum certificado: mantém o adotado na validação cruzada (CEFC retém todas as explicações)
    sem = {e: {**m, "certificado": False} for e, m in meta.items()}
    e, regra = escolher_explicador_operacao(sem, "auto", adot)
    assert e == "finite_difference" and "nenhum" in regra
