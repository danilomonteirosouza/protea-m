"""Provedor de texto Claude (Anthropic), pelo SDK oficial ``anthropic`` (extra ``protea-m[anthropic]``).

- Modelo padrão: ``claude-sonnet-5-5`` (``PROTEA_LLM_MODEL`` para outro).
- Saída estruturada: ``output_config.format`` com o esquema JSON do roteiro. O SDK não aceita restrições
  numéricas nem de tamanho de lista no esquema; elas são removidas aqui e conferidas por V.
- Semente e temperatura: não suportadas pelos modelos atuais (o parâmetro não existe no SDK); a semente de
  cada tentativa é registrada no κ, mas não é enviada. A variação entre tentativas vem do próprio modelo.
- Recusa de segurança (``stop_reason == "refusal"``): a tentativa é registrada como erro do provedor.
  Fallback do lado do servidor (``fallbacks="default"``) ativado por padrão.
- ``PROTEA_LLM_EFFORT`` (low|medium|high|xhigh|max) ajusta ``output_config.effort``; ausente = padrão do modelo.
"""
from __future__ import annotations

import copy
from typing import Any

from .texto import ProvedorTexto, RespostaTexto

MODELO_PADRAO = "claude-sonnet-5-5"
BETA_FALLBACK = "server-side-fallback-2026-07-01"
NAO_SUPORTADO = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                 "minLength", "maxLength", "minItems", "maxItems", "uniqueItems")
LIMITACOES = {"semente": "não suportada (não enviada)", "temperatura": "não suportada (padrão do modelo)"}


def esquema_compativel(esquema: dict) -> dict:
    """Remove do esquema as restrições que a saída estruturada não aceita."""
    e = copy.deepcopy(esquema)

    def limpar(no: Any) -> None:
        if isinstance(no, dict):
            for k in NAO_SUPORTADO:
                no.pop(k, None)
            for v in no.values():
                limpar(v)
        elif isinstance(no, list):
            for v in no:
                limpar(v)
    limpar(e)
    return e


class Anthropic(ProvedorTexto):
    nome = "anthropic"

    def __init__(self, cfg, cliente: Any = None):
        super().__init__(cfg)
        self._cliente = cliente

    @property
    def modelo(self) -> str:
        return self.cfg.modelo or MODELO_PADRAO

    def _cliente_sdk(self):
        if self._cliente is None:
            import anthropic  # dependência opcional: pip install "protea-m[anthropic]"
            kw: dict[str, Any] = {"timeout": self.cfg.timeout, "max_retries": 2}
            if self.cfg.api_key:
                kw["api_key"] = self.cfg.api_key
            if self.cfg.base_url:
                kw["base_url"] = self.cfg.base_url
            self._cliente = anthropic.Anthropic(**kw)
        return self._cliente

    def descricao(self) -> dict:
        d = super().descricao()
        d["limitacoes"] = LIMITACOES
        return d

    def _chamar(self, sistema, usuario, esquema, semente):
        try:
            cliente = self._cliente_sdk()
        except ImportError:
            return RespostaTexto(None, erro='SDK "anthropic" ausente: pip install "protea-m[anthropic]"')
        try:
            import anthropic
            erros_api: tuple = (anthropic.APIStatusError, anthropic.APIConnectionError)
        except ImportError:  # cliente injetado (testes) sem o SDK instalado
            erros_api = ()
        saida: dict[str, Any] = {}
        if esquema:
            saida["format"] = {"type": "json_schema", "schema": esquema_compativel(esquema)}
        effort = self.cfg.extra.get("effort")
        if effort:
            saida["effort"] = effort
        kw: dict[str, Any] = {"model": self.modelo, "max_tokens": 16000, "system": sistema,
                              "messages": [{"role": "user", "content": usuario}]}
        if saida:
            kw["output_config"] = saida
        if self.cfg.extra.get("fallback", True):
            kw.update(betas=[BETA_FALLBACK], fallbacks="default")
        try:
            resp = cliente.beta.messages.create(**kw)
        except erros_api as e:  # sem a chave na mensagem: o SDK não a inclui nos erros
            tipo = getattr(e, "type", None) or type(e).__name__
            status = getattr(e, "status_code", "")
            return RespostaTexto(None, erro=f"Anthropic {status} {tipo}".strip())
        self._versao = getattr(resp, "model", "") or self.modelo
        if getattr(resp, "stop_reason", None) == "refusal":
            det = getattr(resp, "stop_details", None)
            return RespostaTexto(None, erro=f"recusa do modelo ({getattr(det, 'category', None)})")
        texto = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        uso = getattr(resp, "usage", None)
        meta = {"stop_reason": getattr(resp, "stop_reason", None),
                "uso": {"entrada": getattr(uso, "input_tokens", None), "saida": getattr(uso, "output_tokens", None)},
                "semente_enviada": False}
        return RespostaTexto(texto or None, meta=meta, erro=None if texto else "resposta sem texto")
