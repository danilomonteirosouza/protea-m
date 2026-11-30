"""Todos os provedores de texto e de imagem, sem rede e sem chave (clientes falsos e servidores locais)."""
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from PIL import Image

from protea_m.contratos import EXPLICAR
from protea_m.generativo.config import ConfigProvedor
from protea_m.generativo.contingencia import roteiro_contingencia
from protea_m.generativo.especificacao import especificacao_para
from protea_m.generativo.instrucao import gamma
from protea_m.generativo.pagina import LARGURA
from protea_m.generativo.provedores.anthropic_texto import Anthropic, esquema_compativel
from protea_m.generativo.provedores.imagem import Diffusers, criar_provedor_imagem
from protea_m.generativo.provedores.texto import Offline, criar_provedor_texto, extrair_json
from protea_m.generativo.validacao import validar
from protea_m.generativo.visual import psi


@pytest.fixture
def caso(reg, omega):
    s = especificacao_para(6, EXPLICAR, reg)
    return s, gamma(s, omega), roteiro_contingencia(s, omega)


# ------------------------------------------------------------------ Anthropic (cliente falso)
class _Mensagens:
    def __init__(self, resposta=None, erro=None):
        self.resposta, self.erro, self.chamadas = resposta, erro, []

    def create(self, **kw):
        self.chamadas.append(kw)
        if self.erro:
            raise self.erro
        return self.resposta


def _cliente(resposta=None, erro=None):
    m = _Mensagens(resposta, erro)
    return SimpleNamespace(beta=SimpleNamespace(messages=m)), m


def _msg(texto, stop="end_turn"):
    return SimpleNamespace(model="claude-sonnet-5-5", stop_reason=stop, stop_details=None,
                           content=[SimpleNamespace(type="text", text=texto)],
                           usage=SimpleNamespace(input_tokens=10, output_tokens=20))


def test_anthropic_saida_estruturada(caso, omega):
    s, c, h = caso
    cli, m = _cliente(_msg(json.dumps(h, ensure_ascii=False)))
    p = Anthropic(ConfigProvedor("anthropic", "claude-sonnet-5-5", api_key="x"), cliente=cli)
    r = p.gerar(c.sistema, c.usuario, c.esquema, semente=7)
    assert r.erro is None and validar(r.objeto, s, omega).valido
    kw = m.chamadas[0]
    assert kw["model"] == "claude-sonnet-5-5" and kw["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in kw and "seed" not in kw  # não suportados: registrados em descricao()
    assert kw["fallbacks"] == "default"
    texto_esq = json.dumps(kw["output_config"]["format"]["schema"])
    assert "minItems" not in texto_esq and "minimum" not in texto_esq
    assert p.descricao()["limitacoes"]["semente"].startswith("não suportada")
    assert p.versao() == "claude-sonnet-5-5"


def test_anthropic_recusa_e_erro(caso):
    _s, c, _h = caso
    cli, _m = _cliente(_msg("", stop="refusal"))
    r = Anthropic(ConfigProvedor("anthropic", "m"), cliente=cli).gerar(c.sistema, c.usuario, c.esquema)
    assert r.erro and "recusa" in r.erro
    cli, _m = _cliente(erro=RuntimeError("falha de rede"))
    r = Anthropic(ConfigProvedor("anthropic", "m"), cliente=cli).gerar(c.sistema, c.usuario, c.esquema)
    assert r.erro and r.objeto is None


def test_anthropic_registrado_na_fabrica():
    p = criar_provedor_texto(ConfigProvedor("anthropic", ""))
    assert p.nome == "anthropic" and p.modelo == "claude-sonnet-5-5"


def test_esquema_compativel_nao_altera_original(caso):
    _s, c, _h = caso
    e = esquema_compativel(c.esquema)
    assert "minItems" in json.dumps(c.esquema) and "minItems" not in json.dumps(e)


# ------------------------------------------------------------------ Ollama e OpenAI/compatível (servidor local)
class _Servidor(BaseHTTPRequestHandler):
    roteiro = None
    pedidos: list = []

    def log_message(self, *a):
        pass

    def _responder(self, obj):
        dados = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        self._responder({"models": [{"name": "qwen", "digest": "abc123"}], "version": "0.0-teste"})

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Servidor.pedidos.append((self.path, dict(self.headers), corpo))
        if self.path == "/api/chat":
            self._responder({"message": {"content": json.dumps(_Servidor.roteiro)}, "eval_count": 5})
        elif self.path.endswith("/chat/completions"):
            self._responder({"model": corpo["model"], "choices": [{"message": {"content": json.dumps(_Servidor.roteiro)}}]})
        else:
            buf = io.BytesIO()
            Image.new("RGB", (32, 48), (200, 220, 240)).save(buf, format="PNG")
            self._responder({"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]})


@pytest.fixture
def servidor():
    srv = HTTPServer(("127.0.0.1", 0), _Servidor)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Servidor.pedidos = []
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_ollama_formato_semente_e_cpu(servidor, caso, omega):
    s, c, h = caso
    _Servidor.roteiro = h
    cfg = ConfigProvedor("ollama", "qwen", servidor, extra={"json_mode": "schema", "num_gpu": 0, "temperatura": 0.7})
    p = criar_provedor_texto(cfg)
    r = p.gerar(c.sistema, c.usuario, c.esquema, semente=42)
    assert validar(r.objeto, s, omega).valido
    corpo = _Servidor.pedidos[0][2]
    assert corpo["format"] == c.esquema and corpo["options"]["seed"] == 42 and corpo["options"]["num_gpu"] == 0
    assert "digest=abc123" in p.versao()


@pytest.mark.parametrize("nome", ["openai", "openai_compatible"])
def test_openai_e_compativel(servidor, caso, omega, nome):
    s, c, h = caso
    _Servidor.roteiro = h
    modo = "schema" if nome == "openai" else "object"
    p = criar_provedor_texto(ConfigProvedor(nome, "m", servidor + "/v1", api_key="k-teste", extra={"json_mode": modo}))
    r = p.gerar(c.sistema, c.usuario, c.esquema, semente=3)
    assert validar(r.objeto, s, omega).valido
    path, cab, corpo = _Servidor.pedidos[0]
    assert path == "/v1/chat/completions" and cab["Authorization"] == "Bearer k-teste"
    assert corpo["response_format"]["type"] == ("json_schema" if modo == "schema" else "json_object")


def test_texto_offline_e_extrair_json(caso):
    _s, c, h = caso
    p = Offline(ConfigProvedor("offline"), gerador=lambda: h)
    assert p.gerar(c.sistema, c.usuario).objeto == h
    assert extrair_json('texto ```json\n{"a": 1}\n``` fim') == {"a": 1}
    assert extrair_json("antes {\"b\": 2} depois") == {"b": 2}
    assert extrair_json("nada") is None


# ------------------------------------------------------------------ imagem
def test_imagem_openai_compativel_pagina(servidor, caso):
    s, _c, h = caso
    cfg = ConfigProvedor("openai_compatible", "img", servidor + "/v1", api_key="k", extra={"modo": "pagina",
                                                                                          "tamanho": "1024x1536"})
    r = criar_provedor_imagem(cfg).gerar(psi(h, s), 1)
    assert r.erro is None and r.imagem.size == (32, 48)
    assert _Servidor.pedidos[-1][2]["prompt"].startswith("Página única")


def test_imagem_diffusers_com_pipeline_falso(caso):
    s, _c, h = caso
    chamadas = []

    def pipe(**kw):
        chamadas.append(kw)
        return SimpleNamespace(images=[Image.new("RGB", (64, 64), (150, 150, 150))])
    pytest.importorskip("torch")
    p = Diffusers(ConfigProvedor("diffusers", "modelo-falso", extra={"modo": "quadros", "tamanho": "64x64",
                                                                     "passos": 1, "guidance": 0.0}))
    p._pipe = pipe
    r = p.gerar(psi(h, s), 5, cenas_traduzidas=["scene"] * len(h["quadros"]))
    assert r.erro is None and len(chamadas) == len(h["quadros"]) and r.imagem.width == 1240
    assert chamadas[0]["num_inference_steps"] == 1


def test_imagem_erro_vira_pagina_offline(caso):
    s, _c, h = caso
    p = Diffusers(ConfigProvedor("diffusers", "x", extra={"modo": "quadros"}))
    p._carregar = lambda: (_ for _ in ()).throw(RuntimeError("sem GPU"))
    r = p.gerar(psi(h, s), 1)
    assert r.erro and r.imagem is not None and r.meta["contingencia_visual"]


def test_imagem_offline(caso):
    s, _c, h = caso
    r = criar_provedor_imagem(ConfigProvedor("offline")).gerar(psi(h, s), 1)
    assert r.erro is None and r.imagem.width == LARGURA
