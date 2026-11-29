"""Comando único ``reproduzir``: fluxo completo com preditivo simulado, sem rede, sem GPU e sem chave real."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from protea_m import integracao
from protea_m.generativo.placeholders import gerar_relatorio

MARSOCH = Path(__file__).resolve().parents[3] / "marsoch" / "v2" / "marsoch_v2.csv"
CHAVE = "chave-de-teste-NAO-REAL-1234567890"


@pytest.fixture
def preditivo_falso(tmp_path, monkeypatch):
    """Etapa preditiva substituída: grava um predicoes_teste.csv mínimo e simula a API do preditivo."""
    if not MARSOCH.exists():
        pytest.skip("MARSOCH ausente")
    d = tmp_path / "preditivo"
    d.mkdir()
    with MARSOCH.open(encoding="utf-8") as f:
        regs = list(csv.DictReader(f))[:40]
    with (d / "predicoes_teste.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "modelo", "nivel_previsto"] + [f"p{k}" for k in range(1, 8)] + ["decisao_occlusion"])
        for i, r in enumerate(regs):
            y = int(r["nivel_matriz"])
            w.writerow([r["id"], "elm", y] + [1.0 if k == y else 0.0 for k in range(1, 8)]
                       + ["EXPLICAR" if i % 2 else "ABSTER"])
    (d / "cefc_explicador_adotado.json").write_text('{"explicador": "occlusion"}', encoding="utf-8")
    (d / "valores.json").write_text(json.dumps({"kappa_w_elm": {"valor": 0.98, "texto": "0,98"}}), encoding="utf-8")
    (d / "manifesto.json").write_text("{}", encoding="utf-8")
    import protea_m.preditivo.verificar as vp
    monkeypatch.setattr(vp, "verificar", lambda out, completo=True: [])

    def etapa(config, refazer, ignorar, log):
        return {"estado": {"config_hash": "h" * 64}, "reutilizado": True, "perfil": "teste", "diretorio": str(d)}
    return etapa


def _mapa(tmp_path):
    tese = tmp_path / "tese" / "textuais"
    tese.mkdir(parents=True)
    (tese / "Resultados.tex").write_text("a\nO número máximo de tentativas foi $R=$ [valor].\nb\n", encoding="utf-8")
    m = tmp_path / "coord" / "MAPA_PLACEHOLDERS.yaml"
    m.parent.mkdir()
    m.write_text(
        "versao: 1\nraiz_tese: tese\nplaceholders:\n"
        "  - {id: gen_R, arquivo: textuais/Resultados.tex, linha: 1, contexto: 'tentativas foi $R=$ [valor]',"
        " fonte: generativo, chave: gen_R}\n"
        "  - {id: kw, arquivo: textuais/Resultados.tex, linha: 3, contexto: 'inexistente', fonte: preditivo,"
        " chave: kappa_w_elm}\n"
        "  - {id: tab, arquivo: textuais/Resultados.tex, linha: 2, fonte: generativo,"
        " artefato: tabelas/tab_resultados_generativo.tex}\n"
        "  - {id: data, arquivo: textuais/Resultados.tex, linha: 2, fonte: manual}\n", encoding="utf-8")
    return m


def test_reproduzir_offline_completo_e_chave_mascarada(tmp_path, preditivo_falso, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["protea_m", "reproduzir", "--provedor", "offline", "--api-key", CHAVE])
    saida = tmp_path / "resultados"
    codigo, man = integracao.reproduzir("offline", CHAVE, n_por_estrato=1, saida=saida, mapa=_mapa(tmp_path),
                                        etapa_preditiva=preditivo_falso, log=lambda *_: None)
    assert codigo == 0, man
    assert sys.argv[-1] == CHAVE  # argv restaurado
    for p in ("manifesto.json", "RELATORIO_PLACEHOLDERS.md", "generativo/valores.json",
              "generativo/tabelas/tab_resultados_generativo.tex", "generativo/figuras/hs_conservadora.png"):
        assert (saida / p).exists(), p
    for arq in saida.rglob("*"):
        if arq.is_file() and arq.suffix in (".json", ".md", ".csv", ".tex"):
            assert CHAVE not in arq.read_text(encoding="utf-8"), arq
    m = json.loads((saida / "manifesto.json").read_text(encoding="utf-8"))
    assert "***" in m["comando"] and m["provedor"]["api_key"] == "fornecida (mascarada)"
    assert m["sementes"]["max_tentativas_R"] == 3 and m["verificacao"]["ok"]
    rel = (saida / "RELATORIO_PLACEHOLDERS.md").read_text(encoding="utf-8")
    assert "| gen_R | textuais/Resultados.tex:2 |" in rel and "linha atualizada" in rel
    assert "0,98" in rel and "artefato gerado" in rel and "preenchimento manual" in rel


def test_reproduzir_anthropic_com_cliente_falso(tmp_path, preditivo_falso, monkeypatch):
    from protea_m.generativo.provedores import anthropic_texto

    class _Msgs:
        def create(self, **kw):
            return SimpleNamespace(model=kw["model"], stop_reason="end_turn", stop_details=None, usage=None,
                                   content=[SimpleNamespace(type="text", text="{}")])
    monkeypatch.setattr(anthropic_texto.Anthropic, "_cliente_sdk",
                        lambda self: SimpleNamespace(beta=SimpleNamespace(messages=_Msgs())))
    codigo, man = integracao.reproduzir("anthropic", CHAVE, provedor_imagem="offline", n_por_estrato=1,
                                        saida=tmp_path / "r", mapa=tmp_path / "sem_mapa.yaml",
                                        etapa_preditiva=preditivo_falso, log=lambda *_: None)
    assert codigo == 0, man
    assert man["provedor"]["texto"]["provedor"] == "anthropic"
    assert man["provedor"]["texto"]["modelo"] == "claude-sonnet-5-5"
    assert "não suportada" in man["provedor"]["texto"]["limitacoes"]["semente"]
    # roteiros "{}" são rejeitados por V (condição i) e a contingência garante histórias válidas
    v = json.loads((tmp_path / "r" / "generativo" / "valores.json").read_text(encoding="utf-8"))["valores"]
    assert v["gen_pct_contingencia"]["valor"] == 100.0 and v["gen_violacao_i"]["valor"] > 0


def test_reproduzir_exige_chave_para_pago(tmp_path, monkeypatch):
    for k in ("PROTEA_LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    codigo, man = integracao.reproduzir("openai", None, saida=tmp_path, log=lambda *_: None,
                                        etapa_preditiva=lambda *a: pytest.fail("não deveria rodar"))
    assert codigo == 2 and "api-key" in man["erro"]


def test_escolha_de_provedores(monkeypatch):
    monkeypatch.setattr(integracao, "imagem_local_disponivel", lambda: (False, "sem GPU CUDA"))
    sob, motivo = integracao.escolher_provedores("anthropic", "k")
    assert sob["PROTEA_LLM_MODEL"] == "claude-sonnet-5-5" and sob["PROTEA_IMG_PROVIDER"] == "offline"
    assert "sem geração de imagem própria" in motivo
    sob, _ = integracao.escolher_provedores("openai", "k")
    assert sob["PROTEA_IMG_PROVIDER"] == "openai" and sob["PROTEA_IMG_MODEL"] == "gpt-image-1"
    assert sob["PROTEA_IMG_API_KEY"] == "k"
    monkeypatch.setattr(integracao, "imagem_local_disponivel", lambda: (True, "diffusers com GPU CUDA"))
    sob, _ = integracao.escolher_provedores("ollama", None)
    assert sob["PROTEA_LLM_MODEL"] == "qwen2.5:14b-instruct" and sob["PROTEA_IMG_PROVIDER"] == "diffusers"
    with pytest.raises(ValueError):
        integracao.escolher_provedores("openai_compatible", None)


def test_argv_mascarado():
    a = integracao.argv_mascarado(["x", "--api-key", CHAVE, f"--api-key={CHAVE}", f"pre{CHAVE}"], [CHAVE])
    assert CHAVE not in " ".join(a) and a[2] == "***"


def test_relatorio_sem_mapa(tmp_path):
    r = gerar_relatorio(tmp_path / "nao_existe.yaml", {}, tmp_path / "R.md")
    assert r["mapa"] is False and "ainda não disponível" in (tmp_path / "R.md").read_text(encoding="utf-8")


def test_relatorio_resolve_adotado_e_fonte_usuario(tmp_path):
    pred = tmp_path / "preditivo"
    pred.mkdir()
    (pred / "valores.json").write_text(json.dumps({"cefc.lime_official.cobertura": {"texto": "0,129"}}),
                                       encoding="utf-8")
    (pred / "cefc_explicador_adotado.json").write_text(json.dumps({"explicador": "lime_official"}),
                                                       encoding="utf-8")
    mapa = tmp_path / "coordenacao" / "MAPA.yaml"
    mapa.parent.mkdir()
    mapa.write_text(
        "versao: 1\nplaceholders:\n"
        "  - {id: a, arquivo: x.tex, linha: 1, contexto: '', fonte: preditivo, chave: 'cefc.{adotado}.cobertura'}\n"
        "  - {id: b, arquivo: x.tex, linha: 2, contexto: '', fonte: usuario}\n"
        "  - {id: c, arquivo: x.tex, linha: 3, contexto: '', fonte: clinico, chave: h1_kappa}\n",
        encoding="utf-8")
    r = gerar_relatorio(mapa, {"preditivo": pred}, tmp_path / "R.md")
    texto = (tmp_path / "R.md").read_text(encoding="utf-8")
    assert r["total"] == 3 and r["preenchidos"] == 1
    assert "0,129" in texto and "cefc.lime_official.cobertura" in texto
    assert "dado do autor" in texto and "estudo clínico ainda não realizado" in texto


def test_reproduzir_com_modelo_de_comparacao(tmp_path, preditivo_falso, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["protea_m", "reproduzir", "--provedor", "offline"])
    saida = tmp_path / "resultados"
    codigo, man = integracao.reproduzir("offline", None, n_por_estrato=1, saida=saida, mapa=_mapa(tmp_path),
                                        etapa_preditiva=preditivo_falso, comparar=["contingencia-b"],
                                        log=lambda *_: None)
    assert codigo == 0, man
    assert len(man["provedor"]["comparacao"]) == 1
    gen = json.loads((saida / "generativo" / "manifesto.json").read_text(encoding="utf-8"))
    assert len(gen["provedores"]) == 2


def test_comparacao_padrao_ollama():
    assert integracao.COMPARACAO_PADRAO["ollama"] == ["qwen2.5:7b-instruct"]
    assert "openai" not in integracao.COMPARACAO_PADRAO  # pagos: só o principal, salvo --comparar


def test_caminhos_publicos_sem_dados_da_maquina():
    from protea_m.caminhos import RAIZ_REPO, comando_publico, publico
    assert publico(RAIZ_REPO / "configs" / "preditivo_full.yaml") == "configs/preditivo_full.yaml"
    assert publico(RAIZ_REPO.parent / "marsoch" / "v2" / "marsoch_v2.csv") == "../marsoch/v2/marsoch_v2.csv"
    assert publico("configs/x.yaml") == "configs/x.yaml" and publico(None) is None
    main = str(RAIZ_REPO / "protea_m" / "__main__.py")
    assert comando_publico([main, "reproduzir", "--provedor", "offline"]) == \
        "python -m protea_m reproduzir --provedor offline"
    main_p = str(RAIZ_REPO / "protea_m" / "preditivo" / "__main__.py")
    assert comando_publico([main_p, "exportar"]).startswith("python -m protea_m.preditivo exportar")
