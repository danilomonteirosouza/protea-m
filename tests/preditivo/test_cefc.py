"""Fidelidade da configuração do CEFC à Metodologia da tese."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("dependable_xai")  # pacote do CEFC (não está no PyPI): testes pulados no CI

from protea_m.cefc.blocos import ESTUDOS, EXPLICADORES, experimento


def test_experimento_fiel_a_metodologia():
    exp = experimento({})
    assert exp["risk_budgets"] == [0.15] and np.isclose(exp["confidence_level"], 0.95)
    assert exp["calibration_role_fractions"] == {"risk_fit": 0.2, "risk_cal": 0.2, "gate_cal": 0.6}
    assert exp["fault_levels"] == [0.1, 0.2, 0.35] and exp["explainer_samples"] == 128
    assert exp["max_calibration_instances"] >= 448 and exp["max_test_instances"] >= 700  # sem 180/300
    c = exp["criterion"]
    assert (c["faith_threshold"], c["necessity_threshold"], c["sufficiency_threshold"], c["stability_threshold"],
            c["loss_threshold"], c["faith_weight"], c["topk"], c["audit_samples"], c["audit_repetitions"],
            c["perturbation_sigma"]) == (0.15, 0.05, 0.25, 0.9, 0.7, 0.55, 3, 24, 2, 0.03)
    assert len(ESTUDOS) == 15 and len(EXPLICADORES) == 6
    assert exp["published_baselines"] == []
    rob = exp["external_shift_validation"]["scenarios"]
    assert rob[0]["levels"] == [0.05, 0.275, 0.50] and rob[1]["levels"] == [0.20, 0.35]


def test_variantes_por_instancia():
    from dependable_xai.faults import build_fault
    exp = experimento({})
    esperado = {"occlusion": 7, "local_surrogate": 13, "permutation_local": 10, "finite_difference": 4,
                "lime_official": 13, "kernel_shap_official": 10}
    for e, n in esperado.items():
        tot = sum((1 if f == "none" else len(exp["fault_levels"])) for f in exp["faults"]
                  if build_fault(f).is_applicable(e))
        assert tot == n, e


def test_n_min():
    from dependable_xai.feasibility import minimum_accepted_for_failures
    assert minimum_accepted_for_failures(0.15, 0.95) == 19
