"""Pipeline ponta a ponta com provedores offline e com um servidor falso compatível com a API da OpenAI."""
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from protea_m.contratos import ABSTER, EXPLICAR, SaidaPreditiva
from protea_m.generativo.config import carregar_config
from protea_m.generativo.contingencia import roteiro_contingencia
from protea_m.generativo.especificacao import especificacao_para
from protea_m.generativo.instrucao import gamma
from protea_m.generativo.pagina import LARGURA
from protea_m.generativo.pipeline import Gerador
from protea_m.generativo.visual import grade, psi


def _saida(y=5, dec=EXPLICAR, ident="T001"):
    p = [0.0] * 7
    p[y - 1] = 1.0
    return SaidaPreditiva(ident, y, p, sum(p[4:]), int(y >= 5), dec, "oclusao", [], "teste-0")


def _cfg(**kw):
    base = {"PROTEA_LLM_PROVIDER": "offline", "PROTEA_IMG_PROVIDER": "offline", "PROTEA_ENV_FILE": "nenhum",
            "PROTEA_SEED": "123", "PROTEA_MAX_TENTATIVAS": "2"}
    base.update(kw)
    return carregar_config(sobrescrever=base)


def test_grade_celula_vazia():
    g = grade(5)
    assert g["colunas"] == 2 and g["linhas"] == 3 and g["celulas_vazias"] == [{"linha": 3, "coluna": 2}]
    assert grade(4)["celulas_vazias"] == []


def test_gamma_deterministico(reg, omega):
    s = especificacao_para(6, EXPLICAR, reg)
    a, b = gamma(s, omega), gamma(s, omega)
    assert a.hash() == b.hash()
    assert "exatamente 5 quadros" in a.usuario
    assert a.esquema["properties"]["quadros"]["minItems"] == 5


def test_psi_texto_e_estilo(reg, omega):
    s = especificacao_para(3, ABSTER, reg)  # conservador: restrição visual ativa, sem texto na página
    h = roteiro_contingencia(s, omega)
    pv = psi(h, s)
    assert "paleta suave" in pv.estilo and not pv.imprimir_texto
    assert "Sem texto na página" in pv.texto
    assert all(q["cena"] in pv.texto for q in h["quadros"])


def test_pipeline_offline(tmp_path, reg):
    g = Gerador(_cfg())
    res = g.gerar(_saida(5), reg, dir_saida=tmp_path / "h")
    assert res.valido_primeira and not res.contingencia
    for f in ("roteiro.json", "especificacao.json", "kappa.json", "pagina.png", "execucao.json"):
        assert (tmp_path / "h" / f).exists()
    img = Image.open(tmp_path / "h" / "pagina.png")
    assert img.width == LARGURA
    # κ é determinístico (mesmo registro, mesma configuração)
    res2 = Gerador(_cfg()).gerar(_saida(5), reg)
    assert res2.kappa["kappa"] == res.kappa["kappa"]
    res3 = Gerador(_cfg(PROTEA_SEED="999")).gerar(_saida(5), reg)
    assert res3.kappa["kappa"] != res.kappa["kappa"]


def test_provedor_indisponivel_nao_derruba(reg):
    cfg = _cfg(PROTEA_LLM_PROVIDER="ollama", PROTEA_LLM_BASE_URL="http://127.0.0.1:9", PROTEA_LLM_TIMEOUT="2")
    res = Gerador(cfg).gerar(_saida(4, ABSTER), reg, gerar_imagem=False)
    assert res.contingencia and len(res.tentativas) == 2
    assert all(t.erro for t in res.tentativas)


class _Falso(BaseHTTPRequestHandler):
    roteiro = None
    pedidos = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Falso.pedidos.append((self.path, dict(self.headers), corpo))
        if self.path.endswith("/chat/completions"):
            out = {"model": corpo["model"], "choices": [{"message": {"content": json.dumps(_Falso.roteiro)}}]}
        else:
            buf = io.BytesIO()
            Image.new("RGB", (64, 96), (200, 220, 240)).save(buf, format="PNG")
            out = {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}
        dados = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)


@pytest.fixture
def servidor():
    srv = HTTPServer(("127.0.0.1", 0), _Falso)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_provedor_pago_so_com_chave_modelo_url(servidor, reg, omega, tmp_path):
    s = especificacao_para(6, EXPLICAR, reg)
    _Falso.roteiro = roteiro_contingencia(s, omega)
    _Falso.pedidos = []
    cfg = _cfg(PROTEA_LLM_PROVIDER="openai_compatible", PROTEA_LLM_BASE_URL=servidor, PROTEA_LLM_MODEL="modelo-x",
               PROTEA_LLM_API_KEY="chave-teste", PROTEA_IMG_PROVIDER="openai_compatible",
               PROTEA_IMG_BASE_URL=servidor, PROTEA_IMG_MODEL="img-x", PROTEA_IMG_API_KEY="chave-img")
    res = Gerador(cfg).gerar(_saida(6), reg, dir_saida=tmp_path)
    assert res.valido_primeira and res.erro_imagem is None
    caminhos = [p for p, _, _ in _Falso.pedidos]
    assert caminhos == ["/v1/chat/completions", "/v1/images/generations"]
    assert _Falso.pedidos[0][1]["Authorization"] == "Bearer chave-teste"
    assert _Falso.pedidos[1][2]["model"] == "img-x"
    assert "chave-teste" not in json.dumps(res.kappa) and "chave-img" not in json.dumps(res.kappa)  # a chave nunca vai para κ
