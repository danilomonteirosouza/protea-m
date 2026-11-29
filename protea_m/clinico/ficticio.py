"""Dados FICTÍCIOS para testar os scripts da validação clínica. NUNCA usar na tese.

As respostas das crianças fictícias são registros sorteados da MARSOCH (sintéticos); as notas
dos especialistas e as sessões são sorteadas. A pasta recebe o arquivo FICTICIO.txt, e a
análise recusa gravar esses resultados em ``resultados_tese/``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..preditivo.dados import VARIAVEIS_ENTRADA
from .formularios import AFIRMACOES_VS, CRITERIOS_FIDELIDADE, ITENS_IVC, PASSOS
from .saida import MARCA_FICTICIO


def gerar(destino: str | Path, marsoch: str | Path, n_criancas: int = 24, n_esp: int = 4,
          semente: int = 7) -> Path:
    rng = np.random.default_rng(semente)
    d = Path(destino)
    d.mkdir(parents=True, exist_ok=True)
    (d / MARCA_FICTICIO).write_text("DADOS FICTÍCIOS DE TESTE — NUNCA USAR NA TESE\n", encoding="utf-8")
    base = pd.read_csv(marsoch)
    amostra = base.sample(n_criancas, random_state=semente).reset_index(drop=True)
    esp = [f"E{k}" for k in range(1, n_esp + 1)]
    cods = [f"C{k:02d}" for k in range(1, n_criancas + 1)]
    col, sor, tem, pred = [], [], [], []
    for c, (_, r) in zip(cods, amostra.iterrows()):
        e1, e2 = rng.choice(esp, 2, replace=False)
        sor.append({"codigo_crianca": c, "especialista_entrada": e1, "especialista_referencia": e2})
        for e in (e1, e2):
            lin = {"codigo_crianca": c, "especialista": e, "data_avaliacao": "2027-01-01"}
            lin.update({v: int(r[v]) for v in VARIAVEIS_ENTRADA})
            lin["nivel_atribuido"] = int(np.clip(r.nivel_matriz + rng.choice([-1, 0, 0, 0, 1]), 1, 7))
            col.append(lin)
        tem.append({"codigo_crianca": c, "especialista_manual": e2, "tempo_manual_min": float(rng.normal(55, 10)),
                    "especialista_assistido": e1, "tempo_assistido_min": float(rng.normal(25, 6)),
                    **{f"correcoes_{k}": int(rng.poisson(0.4)) for k in ("formato", "texto", "imagem", "passos",
                                                                          "restricoes")}})
        y = int(np.clip(r.nivel_matriz + rng.choice([-1, 0, 0, 1]), 1, 7))
        p = rng.dirichlet(np.ones(7) * 0.3)
        p = 0.4 * p + 0.6 * np.eye(7)[y - 1]
        f = float(p[4:].sum())
        dec = "EXPLICAR" if rng.random() < 0.6 else "ABSTER"
        top3 = [] if dec == "ABSTER" else [{"variavel": v, "atribuicao": float(rng.normal())}
                                           for v in rng.choice(VARIAVEIS_ENTRADA, 3, replace=False)]
        pred.append({"codigo_crianca": c, "nivel_previsto": y, **{f"p{k + 1}": float(p[k]) for k in range(7)},
                     "f_binaria": f, "pred_binaria": int(f >= 0.5), "decisao_cefc": dec, "explicador": "oclusao",
                     "top3": json.dumps(top3), "versao_modelo": "ficticio"})
    pd.DataFrame(col).to_csv(d / "coleta_etapa1a.csv", index=False)
    pd.DataFrame(sor).to_csv(d / "sorteio_etapa1a.csv", index=False)
    pd.DataFrame(tem).to_csv(d / "tempos_etapa1a.csv", index=False)
    pd.DataFrame(pred).to_csv(d / "predicoes_protea.csv", index=False)
    pd.DataFrame({"codigo_crianca": cods, "nivel_consenso": [int(x) for x in amostra.nivel_matriz]}).to_csv(
        d / "consenso_etapa1a.csv", index=False)
    pd.DataFrame({"especialista": esp, "formacao": "Fonoaudiologia", "anos_experiencia": rng.integers(2, 15, n_esp),
                  "etapa1d": [1, 1] + [0] * (n_esp - 2), "validou_base": 0}).to_csv(d / "especialistas.csv", index=False)
    tc = base.groupby("nivel_matriz", group_keys=False).sample(4, random_state=semente + 1)
    pd.DataFrame([{"especialista": e, "id_registro": i, "nivel_atribuido": int(np.clip(n + rng.choice([-1, 0, 1]), 1, 7)),
                   "plausivel": "sim" if rng.random() < 0.85 else "nao"}
                  for e in esp[:2] for i, n in zip(tc.id, tc.nivel_matriz)]).to_csv(d / "teste_cego_base.csv", index=False)
    from .preparo import sortear_explicacoes
    chave = pd.read_csv(sortear_explicacoes(d / "predicoes_protea.csv", d / "chave_explicacoes_etapa1b.csv", semente),
                        dtype=str)
    origem = {(c, x): o for c, x, o in zip(chave.codigo_crianca, chave.explicacao, chave.origem)}
    av = []
    for c, pr in zip(cods, pred):
        for e in esp[:2]:
            for x in ("A", "B") if pr["decisao_cefc"] == "EXPLICAR" else ("",):
                base_nota = 4 if origem.get((c, x)) == "liberada" else 2.5
                av.append({"codigo_crianca": c, "especialista": e, "explicacao": x,
                           **{k: int(np.clip(round(rng.normal(base_nota, 0.8)), 1, 5))
                              for k in ("justificam", "compreensivel", "confianca")},
                           "caso_fronteira": ("sim" if rng.random() < 0.6 else "nao") if pr["decisao_cefc"] == "ABSTER" else ""})
    pd.DataFrame(av).to_csv(d / "avaliacao_etapa1b.csv", index=False)
    iv = []
    for rod, media in ((1, 3.3), (2, 3.7)):
        for c in cods[:8]:
            for e in esp:
                iv.append({"rodada": rod, "kappa_historia": f"PM-FICT{c}", "codigo_crianca": c, "especialista": e,
                           **{i: int(np.clip(round(rng.normal(media, 0.6)), 1, 4)) for i in ITENS_IVC}})
    pd.DataFrame(iv).to_csv(d / "ivc_etapa1c.csv", index=False)
    ses, fid = [], []
    for k, part in enumerate(["P1", "P2", "P3", "P4"]):
        nA, nB = 6 + 3 * k, 6
        s = 0
        for fase, n, prob in (("A", nA, 0.25), ("B", nB, 0.8), ("M", 2, 0.75), ("G", 1, 0.7)):
            for _ in range(n):
                s += 1
                passos = {p: ("I" if rng.random() < prob else rng.choice(["V", "G", "M", "F", "N"])) for p in PASSOS}
                lin = {"participante": part, "sessao": s, "data": "2027-02-01", "fase": fase, "kappa_historia": "",
                       "observador": "principal", **passos, "latencia_s": float(rng.normal(30 if fase == "A" else 12, 4)),
                       "sobrecarga_n": int(rng.poisson(2 if fase == "A" else 0.7)), "sobrecarga_tipos": "",
                       "quadros_engajamento": 3, "quadros_total": 4, "duracao_min": 35}
                ses.append(lin)
                if rng.random() < 0.3:
                    seg = dict(lin, observador="segundo")
                    seg.update({p: (v if rng.random() < 0.9 else "V") for p, v in passos.items()})
                    ses.append(seg)
                fid.append({"participante": part, "sessao": s, **{c: int(rng.random() < 0.95) for c in CRITERIOS_FIDELIDADE}})
    pd.DataFrame(ses).to_csv(d / "sessoes_etapa2.csv", index=False)
    pd.DataFrame(fid).to_csv(d / "fidelidade_etapa2.csv", index=False)
    pd.DataFrame({"participante": ["P1", "P2", "P3", "P4"], "codigo_crianca": cods[:4], "ordem": [1, 2, 3, 4]}).to_csv(
        d / "ordem_etapa2.csv", index=False)
    vs = [{"respondente": f"R{k}", "grupo": g, **{a: int(rng.integers(3, 6)) for a in AFIRMACOES_VS}}
          for k, g in enumerate(["responsavel"] * 4 + ["especialista"] * n_esp)]
    pd.DataFrame(vs).to_csv(d / "validade_social.csv", index=False)
    return d
