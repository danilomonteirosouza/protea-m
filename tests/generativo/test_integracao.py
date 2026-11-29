"""Integração ponta a ponta (preditor simulado/arquivo) e experimento da tese com provedores offline."""
import csv
import json
from pathlib import Path

import pytest

from protea_m.generativo.config import carregar_config
from protea_m.generativo.pipeline import Gerador
from protea_m.integracao import PreditorArquivo, PreditorSimulado, gerar_historias, ler_registros, salvar_predicoes

MARSOCH = Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv"
OFF = {"PROTEA_LLM_PROVIDER": "offline", "PROTEA_IMG_PROVIDER": "offline", "PROTEA_ENV_FILE": "nenhum"}


@pytest.fixture(scope="module")
def registros():
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    return ler_registros(MARSOCH)[:6]


def test_fluxo_simulado(tmp_path, registros):
    out = gerar_historias(registros, PreditorSimulado(), tmp_path, Gerador(carregar_config(sobrescrever=OFF)))
    assert len(out) == 6
    for r in out:
        pasta = Path(r["pasta"])
        assert (pasta / "pagina.png").exists() and (pasta / "kappa.json").exists()
        assert r["kappa"].startswith("PM-")


def test_predicoes_arquivo_ida_e_volta(tmp_path, registros):
    saidas = PreditorSimulado().prever(registros)
    p = salvar_predicoes(saidas, tmp_path / "predicoes_protea.csv")
    lidas = PreditorArquivo(p).prever(registros)
    assert [s.nivel_previsto for s in lidas] == [s.nivel_previsto for s in saidas]
    assert [s.decisao_cefc for s in lidas] == [s.decisao_cefc for s in saidas]


def test_experimento_offline(tmp_path, registros):
    from protea_m.generativo.experimento import executar
    pred = tmp_path / "predicoes_teste.csv"
    with pred.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "modelo", "nivel_previsto"] + [f"p{k}" for k in range(1, 8)] + ["decisao_occlusion"])
        for i, r in enumerate(ler_registros(MARSOCH)[:60]):
            y = int(r["nivel_matriz"])
            p = [0.0] * 7
            p[y - 1] = 1.0
            w.writerow([r["id"], "elm", y] + p + ["EXPLICAR" if i % 2 else "ABSTER"])
    g = [Gerador(carregar_config(sobrescrever=OFF)), Gerador(carregar_config(sobrescrever=OFF | {"PROTEA_LLM_MODEL": "b"}))]
    m = executar(pred, "occlusion", 1, 7, tmp_path / "gen", g, provisorio=True)
    v = json.loads((tmp_path / "gen" / "valores.json").read_text(encoding="utf-8"))
    assert v["valores"]["gen_R"]["valor"] == 3
    linhas = (tmp_path / "gen" / "tabelas" / "tab_resultados_generativo.tex").read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 8 and all(l.count(" & ") == 2 for l in linhas)
    assert m["amostra"]["n_por_estrato"] == 1 and len(m["amostra"]["ids"]) == len(set(m["amostra"]["ids"]))
    for nome in ("hs_presimbolica", "hs_simbolica", "hs_conservadora"):
        assert (tmp_path / "gen" / "figuras" / f"{nome}.png").exists()
