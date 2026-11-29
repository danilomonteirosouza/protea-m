"""Relatório dos marcadores ``[valor]`` da tese a partir do mapa ``coordenacao/MAPA_PLACEHOLDERS.yaml``.

O relatório só AJUDA a substituição manual: não altera nenhum arquivo da tese.

Formato do mapa (versão 1, proposto pelo GENERATIVO; produzido pelo agente TESE)::

    versao: 1
    raiz_tese: overleaf_cache/67cf33a814ac0e1ee4b1e3fd   # relativa à pasta do mapa/.. (protea-m/); opcional
    placeholders:
      - id: gen_R                                  # identificador único
        arquivo: textuais/Resultados.tex           # relativo à raiz da tese
        linha: 57                                  # linha do marcador
        contexto: "tentativas de geração do roteiro foi $R=$ [valor]"   # trecho literal da linha
        fonte: generativo                          # preditivo | generativo | clinico | usuario | manual
        chave: gen_R                               # chave em resultados_tese/<fonte>/valores.json (vazio = manual)
        campo: texto                               # texto (padrão, já com vírgula decimal) | valor
        artefato: tabelas/tab_x.tex                # opcional: arquivo de resultados_tese/<fonte>/ (tabelas/figuras)

As fontes "clinico" (dados reais, inexistentes por ora), "usuario" e "manual" ficam pendentes no relatório;
chaves com {adotado} recebem o explicador de preditivo/cefc_explicador_adotado.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

FONTES = ("preditivo", "generativo", "clinico")


def _valores(diretorio: Path | None) -> dict:
    if diretorio is None:
        return {}
    p = Path(diretorio) / "valores.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict) and isinstance(d.get("valores"), dict):  # generativo/clínico: {"valores": {...}}
        return d["valores"]
    return d if isinstance(d, dict) else {}


def _localizar(raiz: Path | None, arquivo: str, linha: int | None, contexto: str) -> tuple[int | None, str]:
    """Confere a linha no clone da tese; se o trecho mudou de linha, procura o contexto."""
    if raiz is None or not (raiz / arquivo).exists():
        return linha, "tese não encontrada (linha do mapa)"
    linhas = (raiz / arquivo).read_text(encoding="utf-8").splitlines()
    if linha and 1 <= linha <= len(linhas) and (not contexto or contexto in linhas[linha - 1]):
        return linha, "ok"
    if contexto:
        for i, l in enumerate(linhas, 1):
            if contexto in l:
                return i, f"linha atualizada (mapa: {linha})"
    return linha, "contexto não encontrado na tese"


def gerar_relatorio(mapa: str | Path, diretorios: dict[str, str | Path], destino: str | Path) -> dict:
    """``diretorios``: fonte -> pasta com valores.json (ex.: {"preditivo": "resultados_tese/preditivo", ...})."""
    mapa, destino = Path(mapa), Path(destino)
    dirs = {f: Path(d) for f, d in diretorios.items() if d}
    if not mapa.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(f"# Mapa de placeholders\n\nMapa ainda não disponível: `{mapa}`.\n"
                           "O agente TESE produz `coordenacao/MAPA_PLACEHOLDERS.yaml` (formato em "
                           "`protea_m/generativo/placeholders.py`).\n", encoding="utf-8")
        return {"mapa": False, "total": 0, "preenchidos": 0, "pendentes": 0}
    d = yaml.safe_load(mapa.read_text(encoding="utf-8")) or {}
    raiz = None
    if d.get("raiz_tese"):
        raiz = (mapa.parent.parent / d["raiz_tese"]).resolve()
    cache = {f: _valores(dirs.get(f)) for f in FONTES}
    adotado = ""
    if dirs.get("preditivo") and (dirs["preditivo"] / "cefc_explicador_adotado.json").exists():
        adotado = json.loads((dirs["preditivo"] / "cefc_explicador_adotado.json")
                             .read_text(encoding="utf-8")).get("explicador", "")
    linhas_md = ["# Relatório de placeholders da tese", "",
                 "Gerado por `python -m protea_m reproduzir`. Ajuda a substituição MANUAL dos marcadores "
                 "`[valor]`: nenhum arquivo da tese é alterado.", "",
                 "| id | arquivo:linha | contexto | fonte / chave | valor obtido | situação |",
                 "|---|---|---|---|---|---|"]
    tot = ok = 0
    itens = []
    for p in d.get("placeholders", []) or []:
        tot += 1
        fonte, chave, campo = p.get("fonte", "manual"), p.get("chave") or "", p.get("campo", "texto")
        if "{adotado}" in chave and adotado:
            chave = chave.replace("{adotado}", adotado)
        linha, sit_linha = _localizar(raiz, p.get("arquivo", ""), p.get("linha"), p.get("contexto", ""))
        valor, situacao = "", ""
        if p.get("artefato"):
            art = dirs.get(fonte, Path(".")) / p["artefato"]
            valor = f"`{fonte}/{p['artefato']}`" if art.exists() else ""
            situacao = "artefato gerado" if art.exists() else "ARTEFATO AUSENTE"
        elif fonte == "usuario":
            situacao = "dado do autor (preenchimento manual)"
        elif fonte == "manual" or not chave:
            situacao = "preenchimento manual (sem chave)"
        elif fonte == "clinico" and not cache.get("clinico"):
            situacao = "pendente: estudo clínico ainda não realizado"
        else:
            reg = cache.get(fonte, {}).get(chave)
            if reg is None:
                situacao = "CHAVE AUSENTE em valores.json"
            else:
                v = reg.get(campo) if isinstance(reg, dict) else reg
                valor = "" if v is None else str(v)
                situacao = "ok" if valor else "valor vazio"
        if situacao in ("ok", "artefato gerado"):
            ok += 1
        if sit_linha != "ok":
            situacao = f"{situacao}; {sit_linha}"
        ctx = str(p.get("contexto", "")).replace("|", "\\|")
        val_md = valor.replace("|", "\\|")
        itens.append({**p, "linha_atual": linha, "valor_obtido": valor, "situacao": situacao})
        linhas_md.append(f"| {p.get('id', '')} | {p.get('arquivo', '')}:{linha} | {ctx} | {fonte} / {chave or '---'} "
                         f"| {val_md} | {situacao} |")
    linhas_md += ["", f"Total: {tot}; com valor ou artefato: {ok}; pendentes: {tot - ok}."]
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas_md) + "\n", encoding="utf-8")
    (destino.with_suffix(".json")).write_text(json.dumps(itens, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
    return {"mapa": True, "total": tot, "preenchidos": ok, "pendentes": tot - ok}
