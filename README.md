# PROTEA-M

Framework preditivo-generativo de Histórias Sociais para crianças com Transtorno do Espectro Autista
(TEA) em situações de risco (cenário avaliado: inundação). Código da tese de doutorado.

- **Módulo preditivo** (`protea_m/preditivo/`, `protea_m/cefc/`): ensemble de ELMs sobre as 83 variáveis
  da base MARSOCH v2.2.1, com calibração por *temperature scaling* e contenção de falhas das explicações
  pelo CEFC. Saída por criança: `protea_m.contratos.SaidaPreditiva` (nível previsto ŷ, distribuição
  calibrada, predição binária e decisão EXPLICAR/ABSTER).
- **Módulo generativo** (`protea_m/generativo/`): nível efetivo ỹ, especificação de formato Φ, instrução
  Γ, validação V (condições i–viii), roteiro de contingência, instrução visual ψ, página ilustrada e chave
  de rastreabilidade κ. Agnóstico ao provedor de modelos (pagos ou gratuitos/locais).
- **Validação clínica** (`protea_m/clinico/`): formulários de coleta e scripts das Etapas 1a–1d, 2 e da
  validade social.

O código antigo (SBERT e geração acoplada à OpenAI) está em `legado/`, apenas para histórico.

## Estrutura

```
protea_m/
  contratos.py          interface SaidaPreditiva entre os módulos
  preditivo/  cefc/     módulo preditivo e CEFC (CLI: python -m protea_m.preditivo)
  generativo/           Φ, cenário, idioma, Γ, V, contingência, ψ, página, κ, provedores, experimento
  clinico/              formulários (modelos/*.csv), estatísticas e análises da validação clínica
  integracao.py         registro → SaidaPreditiva → História Social
  __main__.py           CLI: python -m protea_m
configs/
  generativo.yaml       provedores e parâmetros do generativo (as variáveis PROTEA_* têm prioridade)
  cenarios/inundacao.yaml   cenário ω = (passos, estímulos, campos z)
  preditivo_*.yaml      configurações do módulo preditivo
resultados_tese/        saídas usadas na tese (preditivo/ e generativo/)
tests/                  testes (pytest)
legado/                 código anterior (não usado)
```

A base MARSOCH é lida de `../marsoch/v2/marsoch_v2.csv` (repositório
<https://github.com/danilomonteirosouza/marsoch>, versão 2.2.1, clonado ao lado deste).

## Instalação

Python 3.11. Em Windows com proxy/antivírus que intercepta HTTPS, use os certificados do sistema
(`UV_SYSTEM_CERTS=true` com uv, `pip install --use-feature=truststore` com pip).

```bash
uv venv -p 3.11 .venv
uv pip install -e ".[anthropic,dev]"     # núcleo + Claude + testes/lint (sem GPU)
uv pip install -e ".[cefc]"              # LIME/SHAP do CEFC; o pacote dependable_xai (código do artigo,
                                         # fora do PyPI) é importado de ../../modulo_preditivo/src (.pth ou PYTHONPATH)
# imagem local gratuita (opcional; GPU NVIDIA): torch com CUDA + diffusers
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -e ".[imagem]"
```

Testes e lint (o mesmo que o CI em `.github/workflows/ci.yml`; sem rede, sem chave e sem GPU — os
testes que dependem do dependable_xai ou do torch são pulados quando eles não estão instalados):

```bash
ruff check protea_m tests
pytest -q
```

Modelos gratuitos e locais usados na tese:

| Uso | Ferramenta | Modelo | Licença |
|---|---|---|---|
| texto (principal) | [Ollama](https://ollama.com) | `qwen2.5:14b-instruct` (Q4_K_M) | Apache-2.0 |
| texto (comparação) | Ollama | `qwen2.5:7b-instruct` (Q4_K_M) | Apache-2.0 |
| imagem | diffusers | `stabilityai/sdxl-turbo` (fp16) | Stability AI Community License (ver LICENSE.md do modelo no Hugging Face) |

```bash
ollama pull qwen2.5:14b-instruct
ollama pull qwen2.5:7b-instruct
# o SDXL-Turbo é baixado do Hugging Face no primeiro uso
```

## Configuração dos provedores

Prioridade: variáveis de ambiente (ou `.env`, ignorado pelo git) > `configs/generativo.yaml` > padrões.
Copie `.env.example` para `.env` e ajuste. As chaves nunca vão para κ, para o manifesto nem para o git.

| Variável | Valores |
|---|---|
| `PROTEA_LLM_PROVIDER` | `ollama` \| `openai` \| `anthropic` \| `openai_compatible` \| `offline` |
| `PROTEA_LLM_MODEL`, `PROTEA_LLM_BASE_URL`, `PROTEA_LLM_API_KEY` | modelo, URL e chave do provedor de texto |
| `PROTEA_IMG_PROVIDER` | `openai` \| `openai_compatible` \| `diffusers` \| `offline` |
| `PROTEA_IMG_MODEL`, `PROTEA_IMG_BASE_URL`, `PROTEA_IMG_API_KEY` | modelo, URL e chave do provedor de imagem |
| `PROTEA_SEED`, `PROTEA_MAX_TENTATIVAS` | semente global e R (máximo de tentativas do roteiro) |

Opcionais: `PROTEA_LLM_TEMPERATURE`, `PROTEA_LLM_TIMEOUT`, `PROTEA_LLM_JSON_MODE` (schema|object|none),
`PROTEA_LLM_NUM_GPU` (Ollama; 0 = só CPU), `PROTEA_IMG_SIZE`, `PROTEA_IMG_MODO` (pagina|quadros),
`PROTEA_IMG_STEPS`, `PROTEA_IMG_GUIDANCE`, `PROTEA_IMG_TRADUZIR` (en|nao), `PROTEA_IMG_CPU_OFFLOAD`,
`PROTEA_IMG_RESPONSE_FORMAT`, `PROTEA_CONFIG` (outro YAML), `PROTEA_ENV_FILE` (outro .env).

**Gratuito e local** (padrão do `configs/generativo.yaml`): Ollama + diffusers. Outros servidores locais
com API compatível com a da OpenAI (LM Studio, vLLM, llama.cpp server) usam `openai_compatible`:

```bash
PROTEA_LLM_PROVIDER=openai_compatible
PROTEA_LLM_BASE_URL=http://localhost:1234/v1      # LM Studio
PROTEA_LLM_MODEL=<modelo carregado>
```

**Pago** — basta provedor, modelo, URL e chave (Claude: `PROTEA_LLM_PROVIDER=anthropic`,
`PROTEA_LLM_MODEL=claude-sonnet-5-5`, `PROTEA_LLM_API_KEY=...`; semente e temperatura não são suportadas pela
API e ficam registradas como limitação; `PROTEA_LLM_EFFORT` ajusta o esforço):

```bash
PROTEA_LLM_PROVIDER=openai   PROTEA_LLM_MODEL=gpt-5        PROTEA_LLM_BASE_URL=https://api.openai.com/v1   PROTEA_LLM_API_KEY=sk-...
PROTEA_IMG_PROVIDER=openai   PROTEA_IMG_MODEL=gpt-image-1  PROTEA_IMG_BASE_URL=https://api.openai.com/v1   PROTEA_IMG_API_KEY=sk-...
```

OpenRouter (`https://openrouter.ai/api/v1`), Groq (`https://api.groq.com/openai/v1`) e Gemini no modo
compatível (`https://generativelanguage.googleapis.com/v1beta/openai`) usam
`PROTEA_LLM_PROVIDER=openai_compatible` (com `PROTEA_LLM_JSON_MODE=object` se o serviço não aceitar
esquema JSON).

**Sem modelos** (testes): `PROTEA_LLM_PROVIDER=offline` (roteiro de contingência) e
`PROTEA_IMG_PROVIDER=offline` (página desenhada deterministicamente com PIL).

Modos de imagem: `pagina` envia a instrução visual única ψ ao modelo (padrão para OpenAI e compatíveis);
`quadros` gera uma ilustração por quadro e compõe a grade de 2 colunas e o texto (padrão para diffusers,
cujos modelos não escrevem texto legível). Proteção de dados: com provedor externo, a instrução contém só a
especificação, o cenário e o idioma; o uso na validação clínica depende de autorização específica no TCLE.

## Comandos

```bash
python -m protea_m config                     # configuração efetiva (sem chaves)

# registro(s) da MARSOCH ou formulário de coleta (83 variáveis) -> predição -> História Social
python -m protea_m gerar --registros ../marsoch/v2/marsoch_v2.csv --ids MARSOCH2_00001 \
       --preditivo operacao --saida saida/
#   --preditivo operacao | operacao:<dir> | arquivo:<predicoes.csv> | simulado
#   cada história: saida/<id>/{roteiro,especificacao,kappa,instrucao,prompt_visual,execucao,saida_preditiva}.json + pagina.png

python -m protea_m prever --registros coleta.csv --saida predicoes_protea.csv   # validação clínica

# módulo preditivo (rodada da tese)
python -m protea_m.preditivo executar --config configs/preditivo_full.yaml

# validação clínica
python -m protea_m clinico formularios                       # modelos CSV em protea_m/clinico/modelos/
python -m protea_m clinico analisar --dados <pasta com os CSV> --saida <pasta>
python -m protea_m clinico ficticio --saida /tmp/ficticio    # dados FICTÍCIOS para teste (nunca na tese)
```

## Reprodução dos resultados da tese (um comando)

Um único comando, com dois parâmetros (provedor e chave), executa o experimento inteiro:

```bash
# OpenAI (texto gpt-4o; imagem gpt-image-1)
python -m protea_m reproduzir --provedor openai --api-key "$OPENAI_API_KEY"

# Claude / Anthropic (texto claude-sonnet-5-5; a Anthropic não gera imagens: usa diffusers local
# com SDXL-Turbo quando há GPU CUDA, senão o renderizador offline — a escolha fica no manifesto)
python -m protea_m reproduzir --provedor anthropic --api-key "$ANTHROPIC_API_KEY"

# modelo aberto local (Ollama qwen2.5:14b-instruct + diffusers SDXL-Turbo; sem chave)
python -m protea_m reproduzir --provedor ollama

# qualquer servidor compatível com a API da OpenAI (LM Studio, vLLM, OpenRouter, Groq...)
python -m protea_m reproduzir --provedor openai_compatible --api-key KEY --base-url URL --modelo MODELO

# sem modelos (teste do fluxo): roteiros de contingência e páginas desenhadas com PIL
python -m protea_m reproduzir --provedor offline
```

A chave também pode vir de `PROTEA_LLM_API_KEY` (ou `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`). Ela nunca é
gravada: o comando registrado nos manifestos aparece com `--api-key ***`. Opções: `--modelo`, `--base-url`,
`--provedor-imagem`, `--modelo-imagem`, `--n-por-estrato` (3), `--semente-amostra` (20261128),
`--config-preditivo` (`configs/preditivo_full.yaml`), `--refazer-preditivo`, `--saida`, `--mapa`,
`--ignorar-trava`; as variáveis `PROTEA_*` continuam valendo (ex.: `PROTEA_SEED`, `PROTEA_MAX_TENTATIVAS`).

Ordem de execução:

1. **Preditivo** (`protea_m.preditivo.api`): se `resultados_tese/preditivo/` já está concluído com o mesmo
   hash da configuração, é reutilizado; senão a rodada é executada ou retomada pelos checkpoints e exportada
   (tabelas, figuras, `valores.json`, `manifesto.json`, `predicoes_teste.csv`, modelo de operação).
   `--refazer-preditivo` move os resultados existentes para `preditivo_backup_<data>` e refaz tudo. Se outra
   rodada parece estar em andamento (logs/checkpoints alterados há menos de 10 min), o comando para.
2. **Generativo**: amostra estratificada por nível previsto × decisão do CEFC (explicador adotado), roteiros e
   páginas com o provedor escolhido → `resultados_tese/generativo/` (`tabelas/`, `figuras/hs_*.png`,
   `exemplos/`, `historias/`, `valores.json`, `manifesto.json`).
3. **Conferência automática** das saídas exigidas (preditivo e generativo).
4. **`resultados_tese/RELATORIO_PLACEHOLDERS.md`**: para cada marcador `[valor]` da tese listado em
   `coordenacao/MAPA_PLACEHOLDERS.yaml`, arquivo:linha, contexto, chave do `valores.json` e valor obtido.
   O relatório só ajuda a substituição MANUAL: nenhum arquivo da tese é alterado.
5. **`resultados_tese/manifesto.json`** consolidado: versões (código, commit, Python), provedores e modelos,
   escolha da imagem, sementes, R, hash da configuração preditiva, hashes dos manifestos e das predições,
   tempos de cada etapa e resultado da conferência.

Código de saída: 0 = tudo gerado e conferido; 1 = falta alguma saída exigida (listada no fim); 2 = erro.

Execução por partes (equivalente):

```bash
python -m protea_m.preditivo executar --config configs/preditivo_full.yaml
python -m protea_m experimento --predicoes resultados_tese/preditivo/predicoes_teste.csv        --provedores-texto ollama:qwen2.5:14b-instruct ollama:qwen2.5:7b-instruct
```

O segundo comando gera uma coluna por provedor em `tab_resultados_generativo.tex` (o primeiro é o principal:
exemplos e violações).

## Ética e privacidade

O sistema recebe apenas variáveis codificadas, sem nome, data de nascimento ou imagem da criança. Os
formulários usam pseudônimos. Os dados fictícios de teste são marcados (`FICTICIO.txt`) e a análise recusa
gravá-los em `resultados_tese/`. As histórias geradas devem ser revisadas por especialistas antes de
qualquer uso com crianças.

## Licença

Uso acadêmico restrito.
