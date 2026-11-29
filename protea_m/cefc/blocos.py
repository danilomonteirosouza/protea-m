"""Execução do CEFC reutilizando o pacote ``dependable_xai`` (v0.25.24) como biblioteca.

Um bloco = (dobra externa k, explicador). O bloco é executado pelo próprio
``ExplainerBlockRunner`` do artigo, com:
- referência R0 = D_fit padronizado; calibração do CEFC = D_cefc (448); teste = D_te (700);
- todas as instâncias (sem os limites 180/300 do artigo);
- papéis risk-fit / risk-cal / gate-cal = 20/20/60 por instância original;
- 6 explicadores, 5 famílias de falha, severidades {0,10; 0,20; 0,35};
- alpha = 0,15 e delta = 0,05;
- estudos de sensibilidade, fatorial 2x2, referência limpa, comparadores e robustez fora do certificado.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from dependable_xai.block_runner import ExplainerBlockRunner
from dependable_xai.data import DatasetBundle, SplitBundle
from dependable_xai.evaluation import fit_risk_stack
from dependable_xai.explainers import build_explainer
from dependable_xai.observations import (collect_observations, sample_one_variant_per_instance,
                                         split_calibration_by_instance)
from dependable_xai.rng_utils import stable_rng
from dependable_xai.strategy import build_scientific_strategy

NOME_BASE = "marsoch_v2"
NOME_MODELO = "ensemble_elm"

EXPLICADORES = ["occlusion", "local_surrogate", "permutation_local", "finite_difference",
                "lime_official", "kernel_shap_official"]
NOMES_EXPLICADORES = {
    "occlusion": "Oclusão",
    "local_surrogate": "Substituto local",
    "permutation_local": "Permutação local",
    "finite_difference": "Diferenças finitas",
    "lime_official": "LIME",
    "kernel_shap_official": "KernelSHAP",
}
FALHAS = ["none", "insufficient_sampling", "background_corruption", "invalid_neighborhood",
          "surrogate_misspecification", "input_noise"]

METODOS = [
    "full", "no_calibration", "no_prediction_uncertainty", "no_support", "no_concentration",
    "no_stability", "no_faithfulness_signal", "no_surrogate_error", "fixed_threshold",
    "predictive_confidence", "random_gate", "no_abstention", "compact_uncertainty_stability",
    "supervised_prediction_uncertainty", "platt_calibration", "histogram_calibration",
    "ltt_bonferroni", "certified_block_random_gate",
]

ESTUDOS = [
    {"name": "study_target_no_stability", "with_stability": False},
    {"name": "study_target_no_stability_no_detector_stability", "with_stability": False,
     "remove_detector_stability": True},
    {"name": "study_detector_no_stability", "with_stability": True, "remove_detector_stability": True},
    {"name": "study_faith_threshold_010", "faith_threshold": 0.10},
    {"name": "study_faith_threshold_020", "faith_threshold": 0.20},
    {"name": "study_matched_audit_128", "audit_samples": 128},
    {"name": "study_audit_four_repetitions", "audit_repetitions": 4},
    {"name": "study_audit_sigma_005", "perturbation_sigma": 0.05},
    {"name": "study_error_thresholds_strict", "necessity_threshold": 0.04,
     "sufficiency_threshold": 0.2, "stability_threshold": 0.8, "loss_threshold": 0.6},
    {"name": "study_error_thresholds_relaxed", "necessity_threshold": 0.07,
     "sufficiency_threshold": 0.3, "stability_threshold": 0.95, "loss_threshold": 0.8},
    {"name": "study_faith_weight_035", "faith_weight": 0.35},
    {"name": "study_faith_weight_075", "faith_weight": 0.75},
    {"name": "study_clean_reference", "clean_reference": True},
    {"name": "study_topk_1", "topk": 1},
    {"name": "study_topk_5", "topk": 5},
]

CRITERIO = {
    "faith_threshold": 0.15, "necessity_threshold": 0.05, "sufficiency_threshold": 0.25,
    "stability_threshold": 0.9, "loss_threshold": 0.7, "faith_weight": 0.55, "topk": 3,
    "with_stability": True, "audit_samples": 24, "audit_repetitions": 2, "perturbation_sigma": 0.03,
}

ROBUSTEZ = {
    "enabled": True,
    "scenarios": [
        {"name": "unseen_gaussian_severities", "faults": ["input_noise"], "levels": [0.05, 0.275, 0.50]},
        {"name": "unseen_heavy_tailed_mechanism", "faults": ["heavy_tailed_input_noise"],
         "levels": [0.20, 0.35]},
    ],
}


def experimento(cfg_cefc: dict) -> dict:
    """Dicionário de experimento no formato do ``ExplainerBlockRunner`` (fiel à Metodologia)."""
    lim_cal = cfg_cefc.get("max_instancias_cefc") or 10**9
    lim_te = cfg_cefc.get("max_instancias_teste") or 10**9
    exp = {
        "scientific_strategy": "default_v1",
        "faults": list(cfg_cefc.get("falhas", FALHAS)),
        "fault_levels": list(cfg_cefc.get("severidades", [0.1, 0.2, 0.35])),
        "explainer_samples": int(cfg_cefc.get("amostras_explicador", 128)),
        "max_calibration_instances": int(lim_cal),
        "max_test_instances": int(lim_te),
        "calibration_role_fractions": {"risk_fit": 0.2, "risk_cal": 0.2, "gate_cal": 0.6},
        "methods": list(cfg_cefc.get("metodos", METODOS)),
        "risk_budgets": [float(cfg_cefc.get("alpha", 0.15))],
        "primary_risk_budget": float(cfg_cefc.get("alpha", 0.15)),
        "confidence_level": 1.0 - float(cfg_cefc.get("delta", 0.05)),
        "calibration_grid_size": 101,
        "fixed_threshold": 0.5,
        "ltt_candidate_count": 6,
        "published_baselines": [],
        "criterion": dict(CRITERIO),
        "review_studies": copy.deepcopy(cfg_cefc.get("estudos", ESTUDOS)),
        "external_shift_validation": copy.deepcopy(cfg_cefc.get("robustez", ROBUSTEZ)),
        "fault_shift_studies": False,
        "calibration_size_studies": False,
    }
    return exp


def semente_bloco(semente: int, dobra: int) -> int:
    from protea_m.preditivo.elm import semente_estavel
    return int(semente_estavel("cefc", semente, dobra) % (2**31))


def executar_bloco(*, preditor, X_ref, X_cefc, X_te, b_ref, b_cefc, b_te, explicador: str,
                   cfg_cefc: dict, semente: int, dobra: int, logger, scaler=None) -> dict:
    """Executa um bloco (dobra, explicador) com o ExplainerBlockRunner do artigo."""
    exp = experimento(cfg_cefc)
    strategy = build_scientific_strategy("default_v1", exp["criterion"])
    runner = ExplainerBlockRunner(exp, strategy, logger, runtime=None)
    seed = semente_bloco(semente, dobra)
    ds = DatasetBundle(name=NOME_BASE, X=np.vstack([X_ref, X_cefc, X_te]),
                       y=np.concatenate([b_ref, b_cefc, b_te]),
                       feature_names=[f"x{j}" for j in range(X_ref.shape[1])])
    split = SplitBundle(X_train=np.ascontiguousarray(X_ref), X_cal=np.ascontiguousarray(X_cefc),
                        X_test=np.ascontiguousarray(X_te), y_train=b_ref, y_cal=b_cefc, y_test=b_te,
                        scaler=scaler)
    acc = float(np.mean((preditor.f(X_te) >= 0.5).astype(int) == b_te)) if len(X_te) else float("nan")
    t0 = time.perf_counter()
    res = runner.run(dataset=ds, split=split, seed=seed, model_name=NOME_MODELO, predictor=preditor,
                     model_accuracy=acc, explainer_name=explicador, profile="tese")
    return {
        "dobra": dobra, "explicador": explicador, "seed": seed, "exp": exp,
        "segundos": time.perf_counter() - t0,
        "raw_rows": res.raw_rows, "summary_rows": res.summary_rows, "curve_rows": res.curve_rows,
        "partition_rows": res.partition_rows, "skipped_fault_rows": res.skipped_fault_rows,
        "external_shift_rows": res.external_shift_rows,
    }


# ---------------------------------------------------------------------------
# Modelo de operação: calibração e certificação do CEFC sem conjunto de teste,
# com a mesma sequência de geradores aleatórios do ExplainerBlockRunner.
# ---------------------------------------------------------------------------

def calibrar_operacao(*, preditor, X_ref, X_cefc, explicador: str, cfg_cefc: dict, semente: int,
                      logger) -> dict:
    from dependable_xai.query_profiler import QueryProfiledPredictor
    exp = experimento(cfg_cefc)
    strategy = build_scientific_strategy("default_v1", exp["criterion"])
    seed = semente_bloco(semente, 0)
    pred = QueryProfiledPredictor(preditor)
    explainer = build_explainer(explicador, None)
    criterion = strategy.failure_criterion()
    signals = strategy.signal_extractor()
    cal_rng = stable_rng("observations", "calibration", seed, NOME_BASE, NOME_MODELO, explicador)
    part_rng = stable_rng("calibration_roles", seed, NOME_BASE)
    gate_rng = stable_rng("gate_variant", seed, NOME_BASE, NOME_MODELO, explicador)
    params = {"n_samples": exp["explainer_samples"], "radius": 0.5, "ridge": 1.0}
    t0 = time.perf_counter()
    lim = min(len(X_cefc), int(exp["max_calibration_instances"]))
    batch, _ = collect_observations(
        X=X_cefc, reference=X_ref, predictor=pred, explainer=explainer, criterion=criterion,
        signal_extractor=signals, rng=cal_rng, base_parameters=params, limit=lim,
        faults=exp["faults"], fault_levels=exp["fault_levels"], calibration_mode=True,
        ground_truth_criterion=None, logger=logger, phase="operacao_calibracao", progress_every=25)
    parts = split_calibration_by_instance(batch, part_rng, exp["calibration_role_fractions"])
    risk_fit, risk_cal = batch.subset(parts.risk_fit), batch.subset(parts.risk_cal)
    gate = sample_one_variant_per_instance(batch.subset(parts.gate_cal), gate_rng)
    idx = list(range(len(signals.feature_names)))
    stack = fit_risk_stack(strategy=strategy, risk_fit=risk_fit, risk_cal=risk_cal, gate_cal=gate,
                           test=gate, signal_indices=idx)
    policy = strategy.containment_policy(exp["confidence_level"], exp["calibration_grid_size"]).fit(
        stack.gate_risk, stack.gate_failures, exp["risk_budgets"][0],
        selection_risk=stack.selection_risk, selection_failures=stack.selection_failures)
    return {
        "explicador": explicador,
        "estimador": stack.estimator,
        "calibrador": stack.calibrator,
        "limiar": float(policy.threshold),
        "limiar_selecionado": float(policy.selection_threshold),
        "certificado": bool(policy.certified),
        "U": float(policy.upper_bound),
        "n": int(policy.accepted_calibration),
        "k": int(policy.certification_failures),
        "m_gate": int(policy.gate_total),
        "motivo": policy.rejection_reason,
        "instancias": {"risk_fit": int(len(np.unique(risk_fit.instance_ids))),
                       "risk_cal": int(len(np.unique(risk_cal.instance_ids))),
                       "gate_cal": int(len(np.unique(gate.instance_ids)))},
        "observacoes_calibracao": int(len(batch.failures)),
        "prevalencia_erro_calibracao": float(np.mean(batch.failures)),
        "segundos": time.perf_counter() - t0,
        "parametros_explicador": params,
    }
