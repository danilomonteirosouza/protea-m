"""Algoritmo alg:protea_m_gen: geração da História Social multimodal para uma criança."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..contratos import SaidaPreditiva
from .cenario import Cenario, carregar_cenario
from .config import ConfigGenerativo, carregar_config
from .contingencia import roteiro_contingencia
from .especificacao import Especificacao, especificacao_para
from .idioma import Idioma, carregar_idioma
from .instrucao import gamma
from .provedores.imagem import ProvedorImagem, criar_provedor_imagem
from .provedores.texto import Offline as TextoOffline
from .provedores.texto import ProvedorTexto, criar_provedor_texto
from .rastreabilidade import hash_objeto, montar_kappa, semente_historia
from .validacao import validar
from .visual import psi

CAMPOS_Z = ("pessoa_referencia", "objeto_conforto", "experiencias_anteriores", "medos_especificos",
            "limitacoes_mobilidade")


@dataclass
class Tentativa:
    r: int
    semente: int
    tempo_s: float
    erro: str | None
    valido: bool
    violadas: list[str]
    detalhes: dict
    resposta: Any = None


@dataclass
class ResultadoHistoria:
    id: str
    saida_preditiva: dict
    especificacao: dict
    roteiro: dict
    contingencia: bool
    tentativas: list[Tentativa]
    tempo_roteiro_s: float
    tempo_imagem_s: float
    erro_imagem: str | None
    prompt_visual: dict
    kappa: dict
    arquivos: dict = field(default_factory=dict)
    meta_imagem: dict = field(default_factory=dict)
    instrucao: dict = field(default_factory=dict)

    @property
    def valido_primeira(self) -> bool:
        return bool(self.tentativas) and self.tentativas[0].valido

    def resumo(self) -> dict:
        s = self.especificacao
        return {
            "id": self.id, "kappa": self.kappa["kappa"], "nivel_previsto": self.saida_preditiva["nivel_previsto"],
            "decisao_cefc": self.saida_preditiva["decisao_cefc"], "nivel_efetivo": s["nivel_efetivo"],
            "conservador": s["conservador"], "n_tentativas": len(self.tentativas),
            "valido_primeira": self.valido_primeira, "contingencia": self.contingencia,
            "tempo_roteiro_s": round(self.tempo_roteiro_s, 3), "tempo_imagem_s": round(self.tempo_imagem_s, 3),
            "erro_imagem": self.erro_imagem,
            "violadas": [t.violadas for t in self.tentativas if not t.valido],
            "erros_provedor": [t.erro for t in self.tentativas if t.erro],
        }


class Gerador:
    """Mantém provedores, cenário e idioma carregados para gerar várias histórias."""

    def __init__(self, cfg: ConfigGenerativo | None = None, cenario: Cenario | None = None,
                 idioma: Idioma | None = None, provedor_texto: ProvedorTexto | None = None,
                 provedor_imagem: ProvedorImagem | None = None):
        self.cfg = cfg or carregar_config()
        self.cenario = cenario or carregar_cenario(self.cfg.cenario)
        self.idioma = idioma or carregar_idioma(self.cfg.idioma)
        self.ptxt = provedor_texto or criar_provedor_texto(self.cfg.texto)
        self.pimg = provedor_imagem or criar_provedor_imagem(self.cfg.imagem)

    # --- roteiro ---------------------------------------------------------------------------
    def roteiro(self, s: Especificacao, omega: Cenario, semente: int) -> tuple[dict, bool, list[Tentativa], float, dict]:
        c = gamma(s, omega, self.idioma)
        if isinstance(self.ptxt, TextoOffline):
            self.ptxt.gerador = lambda: roteiro_contingencia(s, omega, self.idioma)
        tentativas: list[Tentativa] = []
        t0 = time.perf_counter()
        h_final = None
        for r in range(1, self.cfg.max_tentativas + 1):
            resp = self.ptxt.gerar(c.sistema, c.usuario, c.esquema, semente=semente + r)
            if resp.erro:
                tentativas.append(Tentativa(r, semente + r, resp.tempo_s, resp.erro, False, [], {}, None))
                continue
            res = validar(resp.objeto, s, omega, self.idioma)
            tentativas.append(Tentativa(r, semente + r, resp.tempo_s, None, res.valido, res.violadas, res.detalhes,
                                        resp.objeto if resp.objeto is not None else resp.conteudo))
            if res.valido:
                h_final = resp.objeto
                break
        contingencia = h_final is None
        if contingencia:
            h_final = roteiro_contingencia(s, omega, self.idioma)
        return h_final, contingencia, tentativas, time.perf_counter() - t0, c.para_dict()

    def _traduzir_cenas(self, cenas: list[str], semente: int) -> tuple[list[str] | None, str | None]:
        if self.pimg.idioma_prompt != "en" or self.cfg.imagem.extra.get("traduzir") != "en":
            return None, None
        if isinstance(self.ptxt, TextoOffline):
            return None, "tradução indisponível com provedor de texto offline"
        esquema = {"type": "object", "properties": {"cenas": {"type": "array", "items": {"type": "string"}}},
                   "required": ["cenas"]}
        usuario = ("Translate each scene description to short, concrete English for an image generator. "
                   "Keep people, objects and actions; do not add new elements. Return JSON "
                   '{"cenas": [...]} with the same number of items, in order.\n'
                   + json.dumps({"cenas": cenas}, ensure_ascii=False))
        resp = self.ptxt.gerar("You are a precise translator.", usuario, esquema, semente=semente)
        obj = resp.objeto
        if resp.erro or not isinstance(obj, dict) or not isinstance(obj.get("cenas"), list) \
                or len(obj["cenas"]) != len(cenas) or not all(isinstance(x, str) for x in obj["cenas"]):
            return None, resp.erro or "tradução inválida"
        return obj["cenas"], None

    # --- história completa -----------------------------------------------------------------
    def roteirizar(self, saida: SaidaPreditiva, registro: Mapping[str, Any],
                   z: Mapping[str, Any] | None = None) -> ResultadoHistoria:
        """Etapas de texto: ỹ, s_i, Γ, tentativas/V, contingência, ψ, κ e tradução das cenas (se preciso)."""
        z = dict(z or {k: registro.get(k) for k in CAMPOS_Z if registro.get(k)})
        omega = self.cenario.com_z(z)
        s = especificacao_para(saida.nivel_previsto, saida.decisao_cefc, registro)
        semente = semente_historia(self.cfg.semente, saida.id)
        h, contingencia, tentativas, t_rot, instr = self.roteiro(s, omega, semente)
        pv = psi(h, s)
        kappa = montar_kappa(
            saida.id, s.para_dict(), {"id": omega.id, "versao": omega.versao, "hash": omega.hash()},
            self.idioma.codigo, self.ptxt.descricao(), self.pimg.descricao(), self.cfg.semente, semente,
            saida.versao_modelo, instr["hash"], hash_objeto(h))
        res = ResultadoHistoria(saida.id, saida.para_dict(), s.para_dict(), h, contingencia, tentativas, t_rot,
                                0.0, None, pv.para_dict(), kappa)
        res.instrucao = instr
        t0 = time.perf_counter()
        trad, erro_trad = self._traduzir_cenas(pv.cenas, semente)
        res.meta_imagem["tempo_traducao_s"] = time.perf_counter() - t0
        if erro_trad:
            res.meta_imagem["erro_traducao"] = erro_trad
        if trad:
            res.meta_imagem["cenas_traduzidas"] = trad
        return res

    def ilustrar(self, res: ResultadoHistoria, dir_saida: str | Path | None = None):
        """img_i = P_img(ψ(H_i, s_i)); grava os arquivos quando ``dir_saida`` é dado."""
        from .visual import PromptVisual
        s = Especificacao.de_dict(res.especificacao)
        pv = PromptVisual(**res.prompt_visual)
        rodape = f"PROTEA-M | {res.kappa['kappa']} | mediação: {s.descricao()['mediacao_adulto']}"
        t0 = time.perf_counter()
        resp = self.pimg.gerar(pv, res.kappa["componentes"]["semente"], rodape=rodape,
                               cenas_traduzidas=res.meta_imagem.get("cenas_traduzidas"))
        res.tempo_imagem_s = time.perf_counter() - t0 + res.meta_imagem.get("tempo_traducao_s", 0.0)
        res.erro_imagem = resp.erro
        res.meta_imagem.update(resp.meta)
        if dir_saida is not None:
            res.arquivos = salvar(res, resp.imagem, Path(dir_saida), res.instrucao, s)
        return resp.imagem

    def gerar(self, saida: SaidaPreditiva, registro: Mapping[str, Any], dir_saida: str | Path | None = None,
              z: Mapping[str, Any] | None = None, gerar_imagem: bool = True) -> ResultadoHistoria:
        res = self.roteirizar(saida, registro, z)
        if gerar_imagem:
            self.ilustrar(res, dir_saida)
        elif dir_saida is not None:
            res.arquivos = salvar(res, None, Path(dir_saida), res.instrucao, Especificacao.de_dict(res.especificacao))
        return res

    def liberar_texto(self) -> None:
        """Descarrega o modelo do Ollama da GPU (antes de gerar imagens localmente)."""
        if self.ptxt.nome == "ollama":
            import requests
            try:
                requests.post(f"{self.cfg.texto.base_url}/api/generate",
                              json={"model": self.ptxt.modelo, "keep_alive": 0}, timeout=30)
            except Exception:
                pass


def salvar(res: ResultadoHistoria, img, pasta: Path, instrucao: dict, s: Especificacao) -> dict:
    pasta.mkdir(parents=True, exist_ok=True)
    arq = {}

    def _json(nome, obj):
        p = pasta / nome
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        arq[nome] = str(p)

    _json("roteiro.json", res.roteiro)
    _json("especificacao.json", {"vetor": s.vetor(), "descricao": s.descricao(), **s.para_dict()})
    _json("kappa.json", res.kappa)
    _json("saida_preditiva.json", res.saida_preditiva)
    _json("instrucao.json", instrucao)
    _json("prompt_visual.json", res.prompt_visual)
    _json("execucao.json", {"resumo": res.resumo(), "tentativas": [t.__dict__ for t in res.tentativas],
                            "meta_imagem": res.meta_imagem})
    if img is not None:
        p = pasta / "pagina.png"
        from .pagina import DPI
        img.save(p, dpi=(DPI, DPI))
        arq["pagina.png"] = str(p)
    return arq
