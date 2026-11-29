"""Preparo de materiais do estudo: explicações A/B às cegas (Etapa 1b), amostra da Etapa 1d e regra PROC."""
from __future__ import annotations

import csv
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

from ..preditivo.dados import FAIXAS_PROC, VARIAVEIS_ENTRADA

DIR_MARSOCH = Path(__file__).resolve().parents[3] / "marsoch"
OCULTAS_1D = ("nivel_matriz", "alvo_binario", "canal_comunicacao", "proc_expressiva", "proc_compreensao",
              "proc_cognitivo", "proc_total", "fold", "subconjunto_binario")


@lru_cache(maxsize=1)
def _gerador_marsoch():
    """Importa (somente leitura) o gerador da MARSOCH para reutilizar a pontuação do PROC e o texto."""
    if str(DIR_MARSOCH) not in sys.path:
        sys.path.insert(0, str(DIR_MARSOCH))
    import gerar_marsoch_v2  # noqa: E402
    return gerar_marsoch_v2


def pontuar_proc(registro: dict) -> int:
    """Pontuação total do PROC (0–200) a partir dos itens do formulário (mesmas regras da MARSOCH)."""
    g = _gerador_marsoch()
    reg = {k: int(float(registro[k])) for k in VARIAVEIS_ENTRADA}
    return int(sum(g.pontuar_proc(reg)))


def nivel_regra_proc(registro: dict) -> int:
    """Nível da Matriz pela Tabela de cruzamento aplicada à pontuação total do PROC."""
    t = pontuar_proc(registro)
    for lo, hi, nivel in FAIXAS_PROC:
        if lo <= t <= hi:
            return nivel
    raise ValueError(f"pontuação PROC fora de 0..200: {t}")


def sortear_explicacoes(predicoes_csv: str | Path, destino: str | Path, semente: int = 20261128) -> Path:
    """Para cada criança com EXPLICAR: explicação liberada (top-3) e controle (3 variáveis sorteadas entre
    as demais), com rótulos A/B em ordem sorteada. Grava a chave (guardada fora do alcance dos especialistas)."""
    rng = random.Random(semente)
    linhas = []
    with open(predicoes_csv, encoding="utf-8") as f:
        for p in csv.DictReader(f):
            if p["decisao_cefc"] != "EXPLICAR":
                continue
            lib = [t["variavel"] for t in json.loads(p["top3"] or "[]")]
            ctl = rng.sample([v for v in VARIAVEIS_ENTRADA if v not in lib], 3)
            ordem = [("liberada", lib), ("controle", ctl)]
            rng.shuffle(ordem)
            for rot, (origem, vs) in zip("AB", ordem):
                linhas.append({"codigo_crianca": p["codigo_crianca"], "explicacao": rot, "origem": origem,
                               "variaveis": json.dumps(vs, ensure_ascii=False)})
    d = Path(destino)
    d.parent.mkdir(parents=True, exist_ok=True)
    with d.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["codigo_crianca", "explicacao", "origem", "variaveis"])
        w.writeheader()
        w.writerows(linhas)
    return d


def amostra_etapa1d(destino: str | Path, n_por_nivel: int, semente: int = 20261128,
                    marsoch: str | Path | None = None) -> Path:
    """Amostra estratificada (n por nível) de registros sintéticos no formato textual da base, sem o
    nível-alvo, a pontuação do PROC e a especificação da História Social."""
    g = _gerador_marsoch()
    caminho = Path(marsoch or DIR_MARSOCH / "v2" / "marsoch_v2.csv")
    with caminho.open(encoding="utf-8") as f:
        regs = [{k: (v if k == "id" else int(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    rng = random.Random(semente)
    escolhidos = []
    for nivel in range(1, 8):
        escolhidos += rng.sample([r for r in regs if r["nivel_matriz"] == nivel], n_por_nivel)
    rng.shuffle(escolhidos)
    linhas = []
    for r in escolhidos:
        t = g.linha_texto(r)
        linhas.append({k: v for k, v in t.items()
                       if not (k.startswith("HS:") or k.startswith("PROC:") or k in
                               ("Nível da Matriz", "Nome do nível da Matriz", "Alvo binário", "Canal de comunicação",
                                "Fold", "Subconjunto binário"))})
    d = Path(destino)
    d.parent.mkdir(parents=True, exist_ok=True)
    with d.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return d
