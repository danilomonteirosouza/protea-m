"""Configuração do módulo generativo: variáveis de ambiente (prioridade) > YAML > padrões.

Variáveis (documentadas em ``.env.example``)::

    PROTEA_LLM_PROVIDER   ollama | openai | anthropic | openai_compatible | offline
    PROTEA_LLM_MODEL      ex.: qwen2.5:7b-instruct, gpt-5, llama-3.3-70b-versatile
    PROTEA_LLM_BASE_URL   ex.: http://localhost:11434, https://api.openai.com/v1
    PROTEA_LLM_API_KEY    chave do provedor pago (para openai, OPENAI_API_KEY também vale)
    PROTEA_IMG_PROVIDER   openai | openai_compatible | diffusers | offline
    PROTEA_IMG_MODEL      ex.: stabilityai/sdxl-turbo, gpt-image-1
    PROTEA_IMG_BASE_URL   ex.: https://api.openai.com/v1
    PROTEA_IMG_API_KEY    chave do provedor de imagem pago
    PROTEA_SEED           semente global (inteiro)
    PROTEA_MAX_TENTATIVAS R, número máximo de tentativas do roteiro

Opcionais: PROTEA_LLM_TEMPERATURE, PROTEA_LLM_TIMEOUT, PROTEA_LLM_JSON_MODE (schema|object|none),
PROTEA_IMG_SIZE, PROTEA_IMG_MODO (pagina|quadros), PROTEA_IMG_STEPS, PROTEA_IMG_TIMEOUT,
PROTEA_IMG_TRADUZIR (en|nao), PROTEA_IDIOMA, PROTEA_CENARIO, PROTEA_CONFIG (YAML), PROTEA_ENV_FILE.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

RAIZ = Path(__file__).resolve().parents[2]
CONFIG_PADRAO = RAIZ / "configs" / "generativo.yaml"

URL_PADRAO = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
}
MODELO_PADRAO_TXT = {"ollama": "qwen2.5:14b-instruct", "openai": "gpt-4o", "anthropic": "claude-sonnet-5-5",
                     "offline": "contingencia"}
MODELO_PADRAO_IMG = {"openai": "gpt-image-1", "diffusers": "stabilityai/sdxl-turbo", "offline": "renderizador-pil"}


@dataclass
class ConfigProvedor:
    provedor: str
    modelo: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    timeout: float = 120.0
    extra: dict = field(default_factory=dict)

    def publico(self) -> dict:
        """Sem a chave (vai para o manifesto e para κ)."""
        d = asdict(self)
        d.pop("api_key", None)
        d["api_key_configurada"] = bool(self.api_key)
        return d


@dataclass
class ConfigGenerativo:
    texto: ConfigProvedor
    imagem: ConfigProvedor
    semente: int = 20261128
    max_tentativas: int = 3
    idioma: str = "pt-BR"
    cenario: str = "inundacao"

    def publico(self) -> dict:
        return {"texto": self.texto.publico(), "imagem": self.imagem.publico(), "semente": self.semente,
                "max_tentativas": self.max_tentativas, "idioma": self.idioma, "cenario": self.cenario}


def carregar_env(caminho: str | Path) -> None:
    """Carrega um arquivo .env simples (CHAVE=valor) sem sobrescrever o ambiente."""
    p = Path(caminho)
    if not p.is_file():
        return
    for linha in p.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        k, v = linha.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _get(env: dict, yml: dict, chave_env: str, chave_yml: str, padrao: Any = None) -> Any:
    v = env.get(chave_env)
    if v not in (None, ""):
        return v
    v = yml.get(chave_yml)
    return padrao if v in (None, "") else v


def carregar_config(yaml_path: str | Path | None = None, sobrescrever: dict | None = None) -> ConfigGenerativo:
    """Monta a configuração. ``sobrescrever`` aceita as mesmas chaves das variáveis de ambiente."""
    env_file = os.environ.get("PROTEA_ENV_FILE", str(RAIZ / ".env"))
    carregar_env(env_file)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (sobrescrever or {}).items() if v is not None})
    caminho = Path(yaml_path or env.get("PROTEA_CONFIG") or CONFIG_PADRAO)
    yml_all = yaml.safe_load(caminho.read_text(encoding="utf-8")) if caminho.is_file() else {}
    yml_all = yml_all or {}
    yt, yi = yml_all.get("texto", {}) or {}, yml_all.get("imagem", {}) or {}

    pt = str(_get(env, yt, "PROTEA_LLM_PROVIDER", "provedor", "offline")).lower()
    if str(yt.get("provedor", pt)).lower() != pt:  # YAML de outro provedor: só valem as opções gerais
        yt = {k: v for k, v in yt.items() if k in ("timeout",)}
    chave_t = _get(env, yt, "PROTEA_LLM_API_KEY", "api_key", "")
    if not chave_t and pt == "openai":
        chave_t = env.get("OPENAI_API_KEY", "")
    if not chave_t and pt == "anthropic":
        chave_t = env.get("ANTHROPIC_API_KEY", "")
    texto = ConfigProvedor(
        provedor=pt,
        modelo=str(_get(env, yt, "PROTEA_LLM_MODEL", "modelo", MODELO_PADRAO_TXT.get(pt, ""))),
        base_url=str(_get(env, yt, "PROTEA_LLM_BASE_URL", "base_url", URL_PADRAO.get(pt, ""))).rstrip("/"),
        api_key=str(chave_t or ""),
        timeout=float(_get(env, yt, "PROTEA_LLM_TIMEOUT", "timeout", 180)),
        extra={
            "temperatura": _get(env, yt, "PROTEA_LLM_TEMPERATURE", "temperatura", None),
            "json_mode": str(_get(env, yt, "PROTEA_LLM_JSON_MODE", "json_mode",
                                  "schema" if pt in ("openai", "ollama", "anthropic") else "object")),
            "effort": _get(env, yt, "PROTEA_LLM_EFFORT", "effort", None),  # anthropic
            "num_gpu": _get(env, yt, "PROTEA_LLM_NUM_GPU", "num_gpu", None),  # Ollama: 0 = só CPU
        },
    )
    pi = str(_get(env, yi, "PROTEA_IMG_PROVIDER", "provedor", "offline")).lower()
    if str(yi.get("provedor", pi)).lower() != pi:
        yi = {k: v for k, v in yi.items() if k in ("timeout",)}
    chave_i = _get(env, yi, "PROTEA_IMG_API_KEY", "api_key", "")
    if not chave_i and pi == "openai":
        chave_i = env.get("OPENAI_API_KEY", "")
    imagem = ConfigProvedor(
        provedor=pi,
        modelo=str(_get(env, yi, "PROTEA_IMG_MODEL", "modelo", MODELO_PADRAO_IMG.get(pi, ""))),
        base_url=str(_get(env, yi, "PROTEA_IMG_BASE_URL", "base_url", URL_PADRAO.get(pi, ""))).rstrip("/"),
        api_key=str(chave_i or ""),
        timeout=float(_get(env, yi, "PROTEA_IMG_TIMEOUT", "timeout", 300)),
        extra={
            "tamanho": str(_get(env, yi, "PROTEA_IMG_SIZE", "tamanho",
                                "512x512" if pi == "diffusers" else "1024x1536")),
            "modo": str(_get(env, yi, "PROTEA_IMG_MODO", "modo", "quadros" if pi == "diffusers" else "pagina")),
            "passos": int(_get(env, yi, "PROTEA_IMG_STEPS", "passos", 2)),
            "guidance": float(_get(env, yi, "PROTEA_IMG_GUIDANCE", "guidance", 0.0)),
            "traduzir": str(_get(env, yi, "PROTEA_IMG_TRADUZIR", "traduzir",
                                 "en" if pi == "diffusers" else "nao")),
            "response_format": _get(env, yi, "PROTEA_IMG_RESPONSE_FORMAT", "response_format", None),
            "cpu_offload": str(_get(env, yi, "PROTEA_IMG_CPU_OFFLOAD", "cpu_offload", "nao")).lower()
            in ("1", "sim", "true", "yes"),
        },
    )
    return ConfigGenerativo(
        texto=texto,
        imagem=imagem,
        semente=int(_get(env, yml_all, "PROTEA_SEED", "semente", 20261128)),
        max_tentativas=int(_get(env, yml_all, "PROTEA_MAX_TENTATIVAS", "max_tentativas", 3)),
        idioma=str(_get(env, yml_all, "PROTEA_IDIOMA", "idioma", "pt-BR")),
        cenario=str(_get(env, yml_all, "PROTEA_CENARIO", "cenario", "inundacao")),
    )
