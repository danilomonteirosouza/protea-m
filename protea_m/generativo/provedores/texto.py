"""Provedores de linguagem P_txt (Eq. completamento_json), substituíveis por configuração.

- ``ollama``: API nativa do Ollama (``/api/chat``) com saída estruturada pelo esquema JSON.
- ``openai``: API da OpenAI (``/chat/completions``) com ``response_format`` json_schema.
- ``openai_compatible``: qualquer servidor com a mesma API (LM Studio, vLLM, llama.cpp server,
  OpenRouter, Groq, Gemini no modo compatível, Ollama em ``/v1`` etc.); ``json_mode`` configurável.
- ``anthropic``: Claude pelo SDK oficial (``provedores/anthropic_texto.py``; extra ``[anthropic]``).
- ``offline``: sem modelo; devolve o roteiro determinístico de modelos de frases (testes e
  ambientes sem LLM). As histórias assim geradas são registradas com provedor "offline".

Erros e tempos-limite não derrubam o fluxo: a tentativa é registrada com ``erro`` e conta como
tentativa rejeitada.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from ..config import ConfigProvedor


@dataclass
class RespostaTexto:
    conteudo: str | None
    objeto: Any = None
    erro: str | None = None
    tempo_s: float = 0.0
    meta: dict = field(default_factory=dict)


def extrair_json(conteudo: str | None) -> Any:
    """Converte a resposta em objeto; aceita blocos ```json``` e texto antes/depois do objeto."""
    if conteudo is None:
        return None
    t = conteudo.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                return None
    return None


class ProvedorTexto:
    nome = "base"

    def __init__(self, cfg: ConfigProvedor):
        self.cfg = cfg
        self._versao: str | None = None

    @property
    def modelo(self) -> str:
        return self.cfg.modelo

    def versao(self) -> str:
        return self._versao or ""

    def _chamar(self, sistema: str, usuario: str, esquema: dict | None, semente: int) -> RespostaTexto:
        raise NotImplementedError

    def gerar(self, sistema: str, usuario: str, esquema: dict | None = None, semente: int = 0) -> RespostaTexto:
        t0 = time.perf_counter()
        try:
            r = self._chamar(sistema, usuario, esquema, semente)
        except requests.Timeout:
            r = RespostaTexto(None, erro=f"tempo-limite ({self.cfg.timeout:.0f} s)")
        except requests.RequestException as e:
            r = RespostaTexto(None, erro=f"erro de rede: {type(e).__name__}: {str(e)[:300]}")
        except Exception as e:  # erro inesperado do provedor: registrar e seguir
            r = RespostaTexto(None, erro=f"{type(e).__name__}: {str(e)[:300]}")
        r.tempo_s = time.perf_counter() - t0
        if r.objeto is None and r.conteudo is not None:
            r.objeto = extrair_json(r.conteudo)
        return r

    def descricao(self) -> dict:
        return {"provedor": self.nome, "modelo": self.modelo, "versao": self.versao(),
                "base_url": self.cfg.base_url}


def _temperatura(cfg: ConfigProvedor) -> float | None:
    t = cfg.extra.get("temperatura")
    return None if t in (None, "") else float(t)


class Ollama(ProvedorTexto):
    nome = "ollama"

    def versao(self) -> str:
        if self._versao is None:
            try:
                tags = requests.get(f"{self.cfg.base_url}/api/tags", timeout=10).json()
                dig = next((m.get("digest", "") for m in tags.get("models", [])
                            if m.get("name") == self.modelo or m.get("model") == self.modelo), "")
                ver = requests.get(f"{self.cfg.base_url}/api/version", timeout=10).json().get("version", "")
                self._versao = f"digest={dig[:12]};ollama={ver}"
            except Exception as e:
                self._versao = f"indisponível ({type(e).__name__})"
        return self._versao

    def _chamar(self, sistema, usuario, esquema, semente):
        opcoes: dict[str, Any] = {"seed": int(semente)}
        t = _temperatura(self.cfg)
        opcoes["temperature"] = 0.7 if t is None else t
        if self.cfg.extra.get("num_gpu") not in (None, ""):
            opcoes["num_gpu"] = int(self.cfg.extra["num_gpu"])
        corpo = {"model": self.modelo, "stream": False, "options": opcoes,
                 "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]}
        modo = self.cfg.extra.get("json_mode", "schema")
        if modo == "schema" and esquema:
            corpo["format"] = esquema
        elif modo != "none":
            corpo["format"] = "json"
        resp = requests.post(f"{self.cfg.base_url}/api/chat", json=corpo, timeout=self.cfg.timeout)
        if resp.status_code >= 400:
            return RespostaTexto(None, erro=f"HTTP {resp.status_code}: {resp.text[:300]}")
        d = resp.json()
        meta = {k: d.get(k) for k in ("eval_count", "prompt_eval_count", "total_duration")}
        return RespostaTexto(d.get("message", {}).get("content"), meta=meta)


class OpenAICompativel(ProvedorTexto):
    nome = "openai_compatible"

    def _chamar(self, sistema, usuario, esquema, semente):
        if not self.cfg.base_url:
            return RespostaTexto(None, erro="PROTEA_LLM_BASE_URL não configurada")
        cab = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            cab["Authorization"] = f"Bearer {self.cfg.api_key}"
        corpo: dict[str, Any] = {"model": self.modelo,
                                 "messages": [{"role": "system", "content": sistema},
                                              {"role": "user", "content": usuario}],
                                 "seed": int(semente)}
        t = _temperatura(self.cfg)
        if t is not None:
            corpo["temperature"] = t
        modo = self.cfg.extra.get("json_mode", "object")
        if modo == "schema" and esquema:
            corpo["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "historia_social", "schema": esquema,
                                                        "strict": True}}
        elif modo == "object":
            corpo["response_format"] = {"type": "json_object"}
        resp = requests.post(f"{self.cfg.base_url}/chat/completions", headers=cab, json=corpo,
                             timeout=self.cfg.timeout)
        if resp.status_code >= 400:
            return RespostaTexto(None, erro=f"HTTP {resp.status_code}: {resp.text[:300]}")
        d = resp.json()
        if not self._versao:
            self._versao = f"{d.get('model', '')};{d.get('system_fingerprint') or ''}".strip(";")
        try:
            conteudo = d["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return RespostaTexto(None, erro=f"resposta sem conteúdo: {str(d)[:300]}")
        return RespostaTexto(conteudo, meta={"uso": d.get("usage")})


class OpenAI(OpenAICompativel):
    nome = "openai"


class Offline(ProvedorTexto):
    """Sem LLM: devolve o roteiro de modelos de frases (determinístico)."""

    nome = "offline"

    def __init__(self, cfg: ConfigProvedor, gerador: Callable[[], dict] | None = None):
        super().__init__(cfg)
        self.gerador = gerador

    def versao(self) -> str:
        return "offline-1.0"

    def _chamar(self, sistema, usuario, esquema, semente):
        if self.gerador is None:
            return RespostaTexto(None, erro="provedor offline sem gerador de roteiro")
        h = self.gerador()
        return RespostaTexto(json.dumps(h, ensure_ascii=False), objeto=h)


PROVEDORES_TEXTO = {"ollama": Ollama, "openai": OpenAI, "openai_compatible": OpenAICompativel, "offline": Offline}


def criar_provedor_texto(cfg: ConfigProvedor) -> ProvedorTexto:
    if cfg.provedor == "anthropic":
        from .anthropic_texto import Anthropic
        return Anthropic(cfg)
    try:
        return PROVEDORES_TEXTO[cfg.provedor](cfg)
    except KeyError:
        raise ValueError(f"PROTEA_LLM_PROVIDER inválido: {cfg.provedor!r}; "
                         f"use {sorted([*PROVEDORES_TEXTO, 'anthropic'])}") from None
