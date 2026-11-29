"""Formulários de coleta da validação clínica (modelos CSV) e seus dicionários.

Gera os modelos em ``protea_m/clinico/modelos/`` (``python -m protea_m clinico formularios``).
Os códigos dos participantes são pseudônimos (C01, E1, P1...); nenhum nome é registrado.
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..preditivo.dados import VARIAVEIS_ENTRADA

DIR_MODELOS = Path(__file__).with_name("modelos")

Z = ["pessoa_referencia", "objeto_conforto", "experiencias_anteriores", "medos_especificos", "limitacoes_mobilidade"]
PASSOS = [f"passo_{k}" for k in range(1, 7)]
ITENS_IVC = [f"item_{j}" for j in range(1, 11)]
CRITERIOS_FIDELIDADE = [f"criterio_{j}" for j in range(1, 10)]
AFIRMACOES_VS = [f"afirmacao_{j}" for j in range(1, 6)]

FORMULARIOS: dict[str, list[tuple[str, str]]] = {
    # Etapa 1a — formulário de coleta (83 variáveis de entrada da MARSOCH + nível atribuído + z)
    "coleta_etapa1a.csv": [("codigo_crianca", "pseudônimo da criança (C01, C02...)"),
                           ("especialista", "código do especialista (E1, E2...)"),
                           ("data_avaliacao", "AAAA-MM-DD")]
    + [(v, "variável de entrada da MARSOCH; códigos do codebook v2.2.1") for v in VARIAVEIS_ENTRADA]
    + [("nivel_atribuido", "nível da Matriz atribuído pelo especialista (1 a 7)")]
    + [(z, "campo z do cenário (opcional; sem nomes próprios)") for z in Z]
    + [("observacoes", "texto livre")],
    "sorteio_etapa1a.csv": [("codigo_crianca", "pseudônimo"),
                            ("especialista_entrada", "especialista sorteado cujas respostas entram no PROTEA-M"),
                            ("especialista_referencia", "outro especialista (nível de referência)")],
    "consenso_etapa1a.csv": [("codigo_crianca", "pseudônimo"),
                             ("nivel_consenso", "nível de consenso (1 a 7), com terceiro especialista se preciso")],
    # tempo de trabalho: um especialista por fluxo e por criança (papéis sorteados) e correções por categoria
    "tempos_etapa1a.csv": [("codigo_crianca", "pseudônimo"),
                           ("especialista_manual", "especialista do fluxo manual"),
                           ("tempo_manual_min", "da pontuação da gravação até a História Social manual pronta"),
                           ("especialista_assistido", "especialista do fluxo assistido (formulário + PROTEA-M + revisão)"),
                           ("tempo_assistido_min", "da pontuação até a história gerada revisada, com o tempo do sistema"),
                           ("correcoes_formato", "nº de correções de formato na história gerada"),
                           ("correcoes_texto", "nº de correções de texto"), ("correcoes_imagem", "nº de correções de imagem"),
                           ("correcoes_passos", "nº de correções dos passos de segurança"),
                           ("correcoes_restricoes", "nº de correções das restrições sensoriais")],
    "especialistas.csv": [("especialista", "código"), ("formacao", "Fonoaudiologia | Psicologia | TO | Pedagogia"),
                          ("anos_experiencia", "anos de experiência com TEA"),
                          ("etapa1d", "1 = participa da Etapa 1d"), ("validou_base", "1 = participou da validação da MARSOCH")],
    # Etapa 1d — teste cego sobre registros sintéticos (amostra gerada por amostra_etapa1d)
    "teste_cego_base.csv": [("especialista", "código"), ("id_registro", "id do registro sintético da MARSOCH"),
                            ("nivel_atribuido", "nível atribuído às cegas (1 a 7)"),
                            ("plausivel", "o registro poderia descrever uma criança real? sim | nao")],
    # Etapa 1b — chave das explicações A/B (gerada por sortear_explicacoes; guardada pelo coordenador do estudo)
    "chave_explicacoes_etapa1b.csv": [("codigo_crianca", "pseudônimo"), ("explicacao", "A | B"),
                                      ("origem", "liberada | controle"), ("variaveis", "três variáveis (JSON)")],
    # Etapa 1b — explicações (Tabela tab:form_avaliacao_clinica), uma linha por explicação avaliada
    "avaliacao_etapa1b.csv": [("codigo_crianca", "pseudônimo"), ("especialista", "código"),
                              ("explicacao", "A | B (vazio quando a decisão é ABSTER)"),
                              ("justificam", "as variáveis justificam a predição (1 a 5)"),
                              ("compreensivel", "a explicação é compreensível (1 a 5)"),
                              ("confianca", "aumentaria a confiança na predição (1 a 5)"),
                              ("caso_fronteira", "só para ABSTER: sim | nao"),
                              ("observacoes", "texto livre")],
    # Etapa 1c — validade de conteúdo (Tabela tab:itens_ivc)
    "ivc_etapa1c.csv": [("rodada", "1 ou 2"), ("kappa_historia", "chave κ da História Social avaliada"),
                        ("codigo_crianca", "pseudônimo"), ("especialista", "código")]
    + [(i, "relevância 1 a 4 (1 não relevante; 4 muito relevante)") for i in ITENS_IVC]
    + [("sugestoes", "texto livre")],
    # Etapa 2 — registro de sessão (Tabela tab:form_linha_base)
    "sessoes_etapa2.csv": [("participante", "P1..P4"), ("sessao", "número da sessão"), ("data", "AAAA-MM-DD"),
                           ("fase", "A | B | M (manutenção) | G (generalização)"),
                           ("kappa_historia", "chave κ (fase B)"),
                           ("observador", "principal | segundo (concordância interobservadores)")]
    + [(p, "I = correto e independente; com ajuda: V = dica verbal, G = dica gestual, M = modelação, "
           "F = ajuda física; N = não executado") for p in PASSOS]
    + [("latencia_s", "segundos do alerta até o início do passo 2"),
       ("sobrecarga_n", "nº de sinais de sobrecarga sensorial"), ("sobrecarga_tipos", "ex.: tapar os ouvidos; choro"),
       ("quadros_engajamento", "quadros com atenção ou resposta"), ("quadros_total", "quadros da história"),
       ("duracao_min", "duração da sessão"), ("observacoes", "texto livre")],
    "fidelidade_etapa2.csv": [("participante", "P1..P4"), ("sessao", "número")]
    + [(c, "1 = sim; 0 = não (Tabela tab:checklist_fidelidade)") for c in CRITERIOS_FIDELIDADE],
    "ordem_etapa2.csv": [("participante", "P1..P4"), ("codigo_crianca", "pseudônimo da Etapa 1"),
                         ("ordem", "ordem sorteada de introdução da intervenção")],
    # Validade social (Tabela tab:form_intervencao)
    "validade_social.csv": [("respondente", "código"), ("grupo", "responsavel | especialista")]
    + [(a, "1 a 5") for a in AFIRMACOES_VS] + [("comentarios", "texto livre")],
}


def escrever_modelos(destino: str | Path = DIR_MODELOS) -> list[Path]:
    d = Path(destino)
    d.mkdir(parents=True, exist_ok=True)
    feitos = []
    dic = []
    for nome, cols in FORMULARIOS.items():
        p = d / nome
        with p.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([c for c, _ in cols])
        feitos.append(p)
        dic += [(nome, c, desc) for c, desc in cols]
    p = d / "dicionario_formularios.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arquivo", "coluna", "descricao"])
        w.writerows(dic)
    feitos.append(p)
    return feitos
