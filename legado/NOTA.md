# Código legado (versão anterior à reescrita da tese)

Estes arquivos são a implementação anterior do PROTEA-M, preservados apenas para histórico
(snapshot do estado anterior: commit `c2c3c73`). **Não são usados** pela versão atual nem pelos
resultados da tese.

- `modulo_preditivo.py` (v9.8): pipeline com representações SBERT e o esquema antigo de alvos.
  Substituído por `protea_m/preditivo/` e `protea_m/cefc/` (ensemble de ELMs sobre as 83 variáveis
  da MARSOCH v2.2.1, validação cruzada aninhada e CEFC).
- `modulo_generativo.py`: geração acoplada à API da OpenAI, com o esquema antigo
  (`PlanoIntervencao` etc.). Substituído por `protea_m/generativo/` (especificação Φ, instrução Γ,
  validação V, contingência, provedores agnósticos e chave de rastreabilidade κ).

Para executar a versão atual, ver o `README.md` na raiz do repositório.
