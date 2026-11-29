"""Provedores de imagem P_img (Eq. geracao_imagem_pagina), substituíveis por configuração.

Modos:
- ``pagina``: a instrução visual única ψ(H, s) gera a página inteira (como na Metodologia);
  padrão para ``openai``/``openai_compatible`` (ex.: gpt-image-1).
- ``quadros``: uma ilustração por quadro (Estilo(s) + cena_j) e composição determinística da
  grade e do texto (``pagina.py``); padrão para ``diffusers``, cujos modelos abertos não escrevem
  texto legível.

``offline`` desenha a página sem modelo de imagem (renderizador determinístico com PIL).
Erros e tempos-limite não derrubam o fluxo: a página é composta pelo renderizador offline e o
erro é registrado.
"""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from PIL import Image

from ..config import ConfigProvedor
from ..pagina import compor_pagina
from ..visual import PromptVisual


@dataclass
class RespostaImagem:
    imagem: Image.Image | None
    erro: str | None = None
    tempo_s: float = 0.0
    meta: dict = field(default_factory=dict)


class ProvedorImagem:
    nome = "base"
    idioma_prompt = "pt"

    def __init__(self, cfg: ConfigProvedor):
        self.cfg = cfg

    @property
    def modelo(self) -> str:
        return self.cfg.modelo

    @property
    def modo(self) -> str:
        return self.cfg.extra.get("modo", "pagina")

    def versao(self) -> str:
        return ""

    def descricao(self) -> dict:
        return {"provedor": self.nome, "modelo": self.modelo, "versao": self.versao(), "modo": self.modo,
                "base_url": self.cfg.base_url, "tamanho": self.cfg.extra.get("tamanho")}

    # --- a implementar pelos provedores
    def _imagem(self, prompt: str, semente: int, negativo: str = "") -> Image.Image:
        raise NotImplementedError

    def gerar(self, pv: PromptVisual, semente: int, rodape: str = "",
              cenas_traduzidas: list[str] | None = None) -> RespostaImagem:
        t0 = time.perf_counter()
        meta: dict = {"modo": self.modo}
        try:
            if self.modo == "pagina":
                img = self._imagem(pv.texto, semente)
            else:
                cenas = cenas_traduzidas or pv.cenas
                est = pv.estilo_en if self.idioma_prompt == "en" else pv.estilo
                ilus = [self._imagem(f"{est}. {c}", semente + j, pv.negativo_en) for j, c in enumerate(cenas)]
                meta["prompts_quadros"] = [f"{est}. {c}" for c in cenas]
                img = compor_pagina(pv, ilus, rodape)
            return RespostaImagem(img, tempo_s=time.perf_counter() - t0, meta=meta)
        except requests.Timeout:
            erro = f"tempo-limite ({self.cfg.timeout:.0f} s)"
        except Exception as e:
            erro = f"{type(e).__name__}: {str(e)[:300]}"
        # contingência visual: página composta sem ilustrações geradas
        img = compor_pagina(pv, [None] * len(pv.cenas), rodape)
        meta["contingencia_visual"] = True
        return RespostaImagem(img, erro=erro, tempo_s=time.perf_counter() - t0, meta=meta)


class Offline(ProvedorImagem):
    nome = "offline"

    @property
    def modo(self) -> str:
        return "quadros"

    def versao(self) -> str:
        return "renderizador-pil-1.0"

    def gerar(self, pv, semente, rodape="", cenas_traduzidas=None):
        t0 = time.perf_counter()
        img = compor_pagina(pv, [None] * len(pv.cenas), rodape)
        return RespostaImagem(img, tempo_s=time.perf_counter() - t0, meta={"modo": "offline"})


class OpenAICompativel(ProvedorImagem):
    """``POST {base_url}/images/generations`` (OpenAI e servidores com a mesma API)."""

    nome = "openai_compatible"

    def versao(self) -> str:
        return self.modelo

    def _imagem(self, prompt, semente, negativo=""):
        if not self.cfg.base_url:
            raise RuntimeError("PROTEA_IMG_BASE_URL não configurada")
        cab = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            cab["Authorization"] = f"Bearer {self.cfg.api_key}"
        corpo = {"model": self.modelo, "prompt": prompt, "n": 1, "size": self.cfg.extra.get("tamanho", "1024x1536")}
        if self.cfg.extra.get("response_format"):
            corpo["response_format"] = self.cfg.extra["response_format"]
        r = requests.post(f"{self.cfg.base_url}/images/generations", headers=cab, json=corpo,
                          timeout=self.cfg.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        item = r.json()["data"][0]
        if item.get("b64_json"):
            dados = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            dados = requests.get(item["url"], timeout=self.cfg.timeout).content
        else:
            raise RuntimeError("resposta de imagem sem b64_json nem url")
        return Image.open(io.BytesIO(dados)).convert("RGB")


class OpenAI(OpenAICompativel):
    nome = "openai"


class Diffusers(ProvedorImagem):
    """Modelo aberto local (Hugging Face diffusers), ex.: stabilityai/sdxl-turbo na GPU."""

    nome = "diffusers"
    idioma_prompt = "en"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._pipe = None
        self._ver = ""

    def versao(self) -> str:
        if not self._ver:
            try:
                import diffusers
                import torch
                self._ver = f"diffusers={diffusers.__version__};torch={torch.__version__}"
                try:
                    from huggingface_hub import snapshot_download
                    rev = Path(snapshot_download(self.modelo, local_files_only=True)).name
                    self._ver += f";revisao={rev[:12]}"
                except Exception:
                    pass
            except Exception:
                self._ver = "indisponível"
        return self._ver

    def _carregar(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from diffusers import AutoPipelineForText2Image
        cuda = torch.cuda.is_available()
        kw = {"torch_dtype": torch.float16 if cuda else torch.float32}
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(self.modelo, variant="fp16" if cuda else None, **kw)
        except Exception:
            pipe = AutoPipelineForText2Image.from_pretrained(self.modelo, **kw)
        if cuda and self.cfg.extra.get("cpu_offload"):
            pipe.enable_model_cpu_offload()
        elif cuda:
            pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        return pipe

    def _imagem(self, prompt, semente, negativo=""):
        import torch
        pipe = self._carregar()
        w, h = (int(x) for x in str(self.cfg.extra.get("tamanho", "512x512")).lower().split("x"))
        ger = torch.Generator(device="cpu").manual_seed(int(semente) % (2 ** 63))
        guid = float(self.cfg.extra.get("guidance", 0.0))
        kw = {"prompt": prompt, "num_inference_steps": int(self.cfg.extra.get("passos", 2)),
              "guidance_scale": guid, "width": w, "height": h, "generator": ger}
        if negativo and guid > 1.0:
            kw["negative_prompt"] = negativo
        return pipe(**kw).images[0]

    def liberar(self):
        self._pipe = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


PROVEDORES_IMAGEM = {"offline": Offline, "openai": OpenAI, "openai_compatible": OpenAICompativel,
                     "diffusers": Diffusers}


def criar_provedor_imagem(cfg: ConfigProvedor) -> ProvedorImagem:
    try:
        return PROVEDORES_IMAGEM[cfg.provedor](cfg)
    except KeyError:
        raise ValueError(f"PROTEA_IMG_PROVIDER inválido: {cfg.provedor!r}; use {sorted(PROVEDORES_IMAGEM)}")
