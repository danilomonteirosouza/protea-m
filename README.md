# PROTEA-M

PROTEA-M is a predictive-generative framework that writes personalized Social Stories for children with
Autism Spectrum Disorder (ASD) facing risk situations. The scenario evaluated in the thesis is a flood.
This repository holds the code of the doctoral thesis and every result reported in it.

- **Predictive module** (`protea_m/preditivo/`, `protea_m/cefc/`)
  - An ensemble of Extreme Learning Machines (ELMs) predicts the communicative level (1–7) from the
    83 variables of the MARSOCH v2.2.1 dataset.
  - The predicted probabilities are calibrated by temperature scaling.
  - The release of explanations is controlled by the CEFC method (Calibrated Explanation Fault
    Containment). For each child it outputs EXPLAIN or ABSTAIN.
  - Eight comparators are evaluated in nested cross-validation.
- **Generative module** (`protea_m/generativo/`)
  - Builds a format specification and a prompt, then validates the story (conditions i–viii).
  - Falls back to a contingency script when validation fails, then illustrates the page.
  - Adds a traceability key to each story.
  - Works with any text/image provider, paid or free.
- **Clinical validation** (`protea_m/clinico/`): data-collection forms and analysis scripts for the
  clinical stages.

Code that is no longer used (the old SBERT/OpenAI pipeline) lives in `legado/`, for history only.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
3. [Requirements](#3-requirements)
4. [Setting up the environment](#4-setting-up-the-environment) ([Linux/macOS](#41-linux--macos), [Windows](#42-windows-powershell))
5. [Running the whole experiment](#5-running-the-whole-experiment-one-command)
6. [Outputs](#6-outputs)
7. [Provider configuration](#7-provider-configuration)
8. [Other commands](#8-other-commands)
9. [Running on Code Ocean](#9-running-on-code-ocean)
10. [Reproducibility notes](#10-reproducibility-notes)
11. [Troubleshooting](#11-troubleshooting)
12. [Ethics, privacy and license](#12-ethics-privacy-and-license)

---

## 1. Quick start

```bash
git clone https://github.com/danilomonteirosouza/protea-m.git
git clone https://github.com/danilomonteirosouza/marsoch.git      # dataset, cloned next to protea-m
cd protea-m
python3.11 -m venv .venv && source .venv/bin/activate              # Windows: see section 4.2
pip install -r requirements.txt
python -m protea_m reproduzir --provedor offline                   # end-to-end check, no model, no key
```

Pick the provider that will generate the stories. The command takes just two parameters, the provider
and, for paid providers, the key:

```bash
python -m protea_m reproduzir --provedor openai    --api-key "$OPENAI_API_KEY"
python -m protea_m reproduzir --provedor anthropic --api-key "$ANTHROPIC_API_KEY"
python -m protea_m reproduzir --provedor ollama                    # free, local (configuration used in the thesis)
```

---

## 2. Repository layout

```
protea_m/
  contratos.py            SaidaPreditiva: interface between the predictive and generative modules
  preditivo/              ELM ensemble, comparators, nested CV, metrics, export (CLI: python -m protea_m.preditivo)
  cefc/                   CEFC blocks, operational calibration and analysis
  generativo/             specification, scenario, language, prompt, validation, contingency, image prompt, page,
                          traceability key, providers, experiment
  clinico/                clinical forms (modelos/*.csv), statistics and analyses
  integracao.py           record -> SaidaPreditiva -> Social Story; the `reproduzir` pipeline
  __main__.py             CLI: python -m protea_m
configs/
  preditivo_full.yaml     predictive configuration used in the thesis (also: _smoke, _provisorio)
  generativo.yaml         generative configuration (PROTEA_* environment variables take precedence)
  cenarios/inundacao.yaml flood scenario (steps, stimuli, fields)
  mapa_placeholders.yaml  map of the thesis placeholders, used to build the placeholder report
resultados_tese/          results reported in the thesis (see section 6)
tests/                    pytest suite (runs without network, keys or GPU)
codeocean/postInstall     environment script for Code Ocean (section 9)
run                       one-shot driver script (Code Ocean entry point; also works on Linux/macOS)
requirements*.txt         pinned dependencies (section 3)
.env.example              template for provider settings
legado/                   previous code (not used)
```

The dataset is read from `../marsoch/v2/marsoch_v2.csv`, a clone of
<https://github.com/danilomonteirosouza/marsoch> (v2.2.1) next to this repository. To use another location,
set `PROTEA_MARSOCH_CSV=/path/to/marsoch_v2.csv`. Its SHA-256 is recorded in every manifest. Moving the file
does not change the configuration hash.

---

## 3. Requirements

| Item | Needed for | Version used in the thesis |
|---|---|---|
| Python 3.11 | everything | 3.11.9 |
| `requirements.txt` | everything (CPU; all API providers; tests) | pinned |
| NVIDIA GPU + CUDA, `requirements-gpu.txt` | local images (SDXL-Turbo); faster CEFC | RTX 3060 12 GB, CUDA 12.6, torch 2.14.1 |
| [Ollama](https://ollama.com) | free local text models | 0.40.19; `qwen2.5:14b-instruct`, `qwen2.5:7b-instruct` |
| `requirements-cefc.txt` + `dependable_xai` v0.25.24 | re-running the CEFC stage from scratch only | — |
| Disk | models: about 14 GB (Ollama) + about 7 GB (SDXL-Turbo, fp16); results: about 150 MB | — |

The predictive results of the thesis are committed in `resultados_tese/preditivo/`. `reproduzir` reuses them
when the configuration hash matches, so the CEFC package and a GPU are **not** needed to reproduce the thesis.

| Dependency file | Contents |
|---|---|
| `requirements.txt` | numpy, pandas, scikit-learn, scipy, matplotlib, PyYAML, joblib, pillow, requests, statsmodels, anthropic, pytest, ruff |
| `requirements-gpu.txt` | diffusers, transformers, accelerate, safetensors (install torch with CUDA first) |
| `requirements-cefc.txt` | lime, shap (plus the `dependable_xai` source on `PYTHONPATH`) |

`pyproject.toml` provides the same dependencies as extras: `pip install -e ".[anthropic,dev]"`, `".[imagem]"`, `".[cefc]"`.

---

## 4. Setting up the environment

### 4.1 Linux / macOS

```bash
# 1. code and dataset side by side
git clone https://github.com/danilomonteirosouza/protea-m.git
git clone https://github.com/danilomonteirosouza/marsoch.git
cd protea-m
git checkout tese-v2            # branch with the thesis version of the code

# 2. virtual environment (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 3. dependencies
pip install -r requirements.txt

# 4. optional: local images on an NVIDIA GPU
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-gpu.txt

# 5. optional: free local text models
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:14b-instruct
ollama pull qwen2.5:7b-instruct

# 6. check the installation
ruff check protea_m tests
pytest -q
```

### 4.2 Windows (PowerShell)

```powershell
# 1. code and dataset side by side
git clone https://github.com/danilomonteirosouza/protea-m.git
git clone https://github.com/danilomonteirosouza/marsoch.git
cd protea-m
git checkout tese-v2

# 2. virtual environment (Python 3.11 from python.org; "py" is the Python launcher)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip

# 3. dependencies
pip install -r requirements.txt

# 4. optional: local images on an NVIDIA GPU
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-gpu.txt

# 5. optional: free local text models - install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:14b-instruct
ollama pull qwen2.5:7b-instruct

# 6. check the installation
ruff check protea_m tests
pytest -q
```

On Windows, run the experiment with `python -m protea_m reproduzir ...` (section 5). The `run` script is for
bash, for example on Linux, macOS, WSL or Code Ocean.

### 4.3 Using uv instead of venv + pip (optional)

```bash
uv venv -p 3.11 .venv
uv pip install -r requirements.txt          # add requirements-gpu.txt / requirements-cefc.txt if needed
```

---

## 5. Running the whole experiment (one command)

```bash
python -m protea_m reproduzir --provedor <provider> [--api-key <key>]
```

| `--provedor` | Text (story script) | Image (page) | Key |
|---|---|---|---|
| `openai` | `gpt-4o` | `gpt-image-1` | yes |
| `anthropic` | `claude-sonnet-5-5` | local SDXL-Turbo if a CUDA GPU is available, otherwise the offline renderer (Anthropic models do not generate images) | yes |
| `ollama` | `qwen2.5:14b-instruct` + comparison `qwen2.5:7b-instruct` | local SDXL-Turbo (CUDA) or offline renderer | no |
| `openai_compatible` | model given by `--modelo` at `--base-url` (OpenRouter, Groq, Gemini, LM Studio, vLLM, ...) | `--provedor-imagem` | depends |
| `offline` | contingency scripts (no model) | deterministic renderer | no |

Examples:

```bash
python -m protea_m reproduzir --provedor ollama                                     # thesis configuration
python -m protea_m reproduzir --provedor openai    --api-key "$OPENAI_API_KEY"
python -m protea_m reproduzir --provedor anthropic --api-key "$ANTHROPIC_API_KEY"
python -m protea_m reproduzir --provedor openai_compatible --api-key "$KEY" \
       --base-url https://openrouter.ai/api/v1 --modelo <model-name>
python -m protea_m reproduzir --provedor offline                                    # pipeline check
```

The key can also come from `PROTEA_LLM_API_KEY`, `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. It is never written
to disk: logs and manifests record `--api-key ***`.

**What the command does, in order**

1. **Predictive stage.**
   - If `resultados_tese/preditivo/` was produced with the same configuration hash, it is reused.
   - Otherwise the stage runs or resumes from checkpoints: nested CV of the 9 models, the CEFC blocks, the
     export and the operational model.
2. **Generative stage.**
   - Takes a stratified sample (3 records per predicted level × CEFC decision).
   - Writes one script and one page per record for each text model.
3. **Automatic check** of every output the thesis requires.
4. **Placeholder report**: `RELATORIO_PLACEHOLDERS.md` links each `[valor]` placeholder in the thesis to its
   value or file. It only helps manual filling; the thesis files are never modified.
5. **Consolidated manifest** `manifesto.json`: code version and commit, Python, providers and models,
   image choice, seeds, configuration hash, output hashes, timings and check result.

Exit codes: `0` everything generated and checked; `1` a required output is missing (listed at the end); `2` error.

**Options**

| Option | Default | Meaning |
|---|---|---|
| `--modelo` | provider default | text model |
| `--base-url` | provider default | API URL (`openai_compatible`, remote Ollama) |
| `--provedor-imagem`, `--modelo-imagem` | provider default | `openai`, `openai_compatible`, `diffusers`, `offline` |
| `--comparar M [M ...]` | `ollama`: `qwen2.5:7b-instruct`; others: none | extra text models (one column each in the tables) |
| `--sem-comparacao` | off | run only the main model |
| `--n-por-estrato` | 3 | records per stratum |
| `--semente-amostra` | 20261128 | sampling seed |
| `--config-preditivo` | `configs/preditivo_full.yaml` | predictive configuration |
| `--refazer-preditivo` | off | move existing predictive results to a backup and run them again (needs section 3, CEFC row) |
| `--saida` | `resultados_tese` | output folder |
| `--mapa` | `configs/mapa_placeholders.yaml` | placeholder map |
| `--ignorar-trava` | off | do not stop when another predictive run seems active |

**Running time** on the thesis machine (RTX 3060 12 GB):

| Step | Time |
|---|---|
| Predictive stage from scratch | about 5 h 50 min |
| Predictive stage, reused | seconds |
| Generative stage with Ollama (14B + 7B, 84 stories with images) | about 37 min |

**Running the stages separately**

```bash
python -m protea_m.preditivo executar --config configs/preditivo_full.yaml     # predictive + CEFC + export
python -m protea_m.preditivo verificar --config configs/preditivo_full.yaml    # check the predictive outputs
python -m protea_m experimento --predicoes resultados_tese/preditivo/predicoes_teste.csv \
       --provedores-texto ollama:qwen2.5:14b-instruct ollama:qwen2.5:7b-instruct
```

---

## 6. Outputs

Everything is written to `resultados_tese/`, or to `--saida`:

| Path | Contents |
|---|---|
| `preditivo/tabelas/*.tex` | LaTeX table bodies (classification, calibration, cost, CEFC, statistical tests, ...) |
| `preditivo/figuras/*.pdf` | confusion matrix, ROC, reliability diagram, risk-coverage curve, cost frontier |
| `preditivo/csv/` | data behind each table and figure |
| `preditivo/valores.json` | every number quoted in the text (key → value and formatted text) |
| `preditivo/predicoes_teste.csv` | out-of-fold predictions of all models and CEFC decisions per explainer |
| `preditivo/cefc_explicador_adotado.json` | explainer chosen by the pre-registered rule |
| `preditivo/modelo_operacao/` | frozen operational model (ELM ensemble + CEFC per explainer), versioned |
| `generativo/tabelas/*.tex` | generative results (one column per text model) and validation violations |
| `generativo/figuras/hs_*.png` | example Social Stories (symbolic, pre-symbolic, conservative) |
| `generativo/historias/<model>/<id>/` | script, specification, prompt, image prompt, page, traceability key, run log |
| `generativo/valores.json`, `historias.csv` | generative indicators and one row per story |
| `RELATORIO_PLACEHOLDERS.md` / `.json` | thesis placeholder → value or file, with file:line |
| `manifesto.json` | consolidated manifest of the run |

The thesis tables use these files as they are: paste each `tabelas/*.tex` body into the matching table.

---

## 7. Provider configuration

Precedence: command-line options > environment variables (or a `.env` file, ignored by git) > `configs/generativo.yaml` > defaults.
Copy `.env.example` to `.env` to keep settings. Keys never go into manifests, logs or git.

| Variable | Values |
|---|---|
| `PROTEA_LLM_PROVIDER` | `ollama` \| `openai` \| `anthropic` \| `openai_compatible` \| `offline` |
| `PROTEA_LLM_MODEL`, `PROTEA_LLM_BASE_URL`, `PROTEA_LLM_API_KEY` | text model, URL and key |
| `PROTEA_IMG_PROVIDER` | `openai` \| `openai_compatible` \| `diffusers` \| `offline` |
| `PROTEA_IMG_MODEL`, `PROTEA_IMG_BASE_URL`, `PROTEA_IMG_API_KEY` | image model, URL and key |
| `PROTEA_SEED`, `PROTEA_MAX_TENTATIVAS` | global seed (20261128) and maximum script attempts R (3) |
| `PROTEA_MARSOCH_CSV` | dataset location |
| `PROTEA_CONFIG`, `PROTEA_ENV_FILE` | alternative YAML configuration / `.env` file |

Optional variables:
- **Text:** `PROTEA_LLM_TEMPERATURE`, `PROTEA_LLM_TIMEOUT`, `PROTEA_LLM_JSON_MODE` (`schema`|`object`|`none`),
  `PROTEA_LLM_NUM_GPU` (Ollama; `0` = CPU only), `PROTEA_LLM_EFFORT` (Anthropic).
- **Image:** `PROTEA_IMG_SIZE`, `PROTEA_IMG_MODO` (`pagina`|`quadros`), `PROTEA_IMG_STEPS`, `PROTEA_IMG_GUIDANCE`,
  `PROTEA_IMG_TRADUZIR`, `PROTEA_IMG_CPU_OFFLOAD`, `PROTEA_IMG_RESPONSE_FORMAT`.

OpenAI-compatible endpoints:

| Service | `--base-url` |
|---|---|
| OpenRouter | `https://openrouter.ai/api/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| Google Gemini (compatibility mode) | `https://generativelanguage.googleapis.com/v1beta/openai` |
| LM Studio (local, free) | `http://localhost:1234/v1` |
| vLLM (local, free) | `http://localhost:8000/v1` |

If a service rejects JSON schemas, set `PROTEA_LLM_JSON_MODE=object`. The Anthropic API does not accept a
fixed seed or temperature, and this limitation is recorded in the manifest.

Image modes:
- `pagina` sends a single image prompt; it is the default for OpenAI and compatible services.
- `quadros` draws one illustration per frame and composes the page with the text; it is the default for
  diffusers, whose models cannot write legible text.

| Local model | License |
|---|---|
| `qwen2.5:14b-instruct`, `qwen2.5:7b-instruct` | Apache-2.0 |
| `stabilityai/sdxl-turbo` | Stability AI Community License (see the model card on Hugging Face) |

---

## 8. Other commands

```bash
python -m protea_m config                                   # effective configuration (keys hidden)

# MARSOCH or clinical-form record(s) -> prediction -> Social Story
python -m protea_m gerar --registros ../marsoch/v2/marsoch_v2.csv --ids MARSOCH2_00001 \
       --preditivo operacao --saida output/
#   --preditivo operacao | operacao:<dir> | arquivo:<predictions.csv> | simulado

python -m protea_m prever --registros collection.csv --saida predictions.csv   # predictions for the clinical study

python -m protea_m clinico formularios                      # blank CSV forms in protea_m/clinico/modelos/
python -m protea_m clinico analisar --dados <folder with CSVs> --saida <folder>
python -m protea_m clinico ficticio --saida /tmp/fictitious # FICTITIOUS data for testing only

python -m protea_m.preditivo estado --config configs/preditivo_full.yaml       # configuration hash and finished steps
python -m protea_m.preditivo operacao --config configs/preditivo_full.yaml     # rebuild the operational model
```

---

## 9. Running on Code Ocean

[Code Ocean](https://codeocean.com) runs a *capsule* with four main folders:

| Folder | Use |
|---|---|
| `/code` | code |
| `/data` | input data, read-only |
| `/results` | outputs |
| `/environment` | environment definition (Dockerfile, postInstall) |

A **Reproducible Run** executes the bash script `/code/run`. This repository already ships that script (`run`)
and an environment script (`codeocean/postInstall`).

**Step by step**

1. **Create the capsule.** *New Capsule → Clone from Git*, URL `https://github.com/danilomonteirosouza/protea-m.git`,
   then select the `tese-v2` branch. Alternatively, upload the repository files to `/code`. The `run` file must
   stay at the root of `/code`.
2. **Add the dataset.**
   - Upload `marsoch_v2.csv` from <https://github.com/danilomonteirosouza/marsoch> (`v2/marsoch_v2.csv`) to `/data`.
   - `run` looks for `/data/marsoch_v2.csv`, `/data/marsoch/v2/marsoch_v2.csv` or `/data/v2/marsoch_v2.csv`.
   - Any other location works through `PROTEA_MARSOCH_CSV`.
3. **Set up the environment.**
   - Choose a **Python 3.11** starter environment. For local images, choose a **GPU machine with a CUDA**
     environment.
   - Open *Environment → postInstall* and paste the content of `codeocean/postInstall`. Uncomment the GPU and
     Ollama lines if needed.
   - Build the environment.
4. **Choose the provider.** In the environment editor, add environment variables and attach secrets:
   - `PROTEA_PROVIDER`: `openai`, `anthropic`, `openai_compatible`, `ollama` or `offline` (default `offline`).
   - The provider key as a **secret**, exposed as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `PROTEA_LLM_API_KEY`.
     Code Ocean stores secrets as environment variables and keeps only their names in the capsule.
   - Optional: `PROTEA_LLM_MODEL`, `PROTEA_LLM_BASE_URL`, `PROTEA_IMG_PROVIDER`.
5. **Run.** Click **Reproducible Run**. The script:
   - finds the dataset;
   - starts Ollama and downloads the models when `PROTEA_PROVIDER=ollama`;
   - runs `python -m protea_m reproduzir` with `--saida /results`;
   - copies the predictive tables, figures and values to `/results/preditivo/`.
6. **Collect the results** from `/results`. The layout is described in section 6.

Notes:
- Paid providers, Ollama model downloads and the first SDXL-Turbo download need outbound internet access from
  the capsule.
- The capsule reuses the committed predictive results, so no GPU is needed for `openai` or `offline`.
- `anthropic` and `ollama` without a GPU fall back to the offline page renderer.
- Ollama models need about 14 GB of disk. Check the environment size limits of your Code Ocean deployment.
- The same `run` script works on any Linux/macOS machine: `PROTEA_PROVIDER=ollama ./run`.

---

## 10. Reproducibility notes

- **Seeds.**
  - Global seed: `20261128`.
  - Per-story seed: SHA-256 of the global seed and the record id.
  - Attempt `r` of a story uses seed + r.
- **Configuration hash.** The scientific part of `configs/preditivo_full.yaml` is hashed (`ab750bc6…` for the
  thesis). Checkpoints and results are stamped with it, and a different configuration is refused in the same
  output folder.
- **Checkpoints.** Every predictive block saves a checkpoint, so an interrupted run resumes where it stopped.
- **Explainer rule.** The adopted explainer is chosen by a pre-registered rule (`finite_difference` in the
  cross-validation). The operational model applies the same rule to the explainers certified in its own
  calibration (`lime_official`).
- **Non-determinism.** Text generation by language models is not strictly deterministic, even with a fixed
  seed: re-running the thesis configuration reproduced 79 of 84 scripts. The values reported in the thesis are
  those of the run identified in `resultados_tese/manifesto.json`. All of its scripts, pages and keys are
  committed.
- **Continuous integration.** `.github/workflows/ci.yml` runs `ruff` and `pytest` on Python 3.11 without GPU,
  network or keys. Tests that need `dependable_xai` or torch are skipped automatically.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `SSL: CERTIFICATE_VERIFY_FAILED` / `UnknownIssuer` (corporate proxy or antivirus) | `pip install --use-feature=truststore -r requirements.txt`; with uv: `UV_SYSTEM_CERTS=true`; with git: `git -c http.sslBackend=schannel ...` (Windows) |
| `connection refused` on `localhost:11434` | start Ollama (`ollama serve`, or open the Ollama app on Windows) |
| CUDA out of memory | close other GPU jobs; `PROTEA_LLM_NUM_GPU=0` runs Ollama on the CPU; `PROTEA_IMG_CPU_OFFLOAD=sim` |
| `torch.cuda.is_available()` is `False` | reinstall torch from the CUDA index (section 4) and update the NVIDIA driver |
| `marsoch_v2.csv not found` | clone `marsoch` next to `protea-m` or set `PROTEA_MARSOCH_CSV` |
| "rodada preditiva parece em andamento" (another predictive run seems active) | wait for the other run, or pass `--ignorar-trava` |
| `ModuleNotFoundError: dependable_xai` | only needed with `--refazer-preditivo`; see `requirements-cefc.txt` |
| PowerShell refuses `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

---

## 12. Ethics, privacy and license

- The system receives only coded variables: no name, birth date or image of the child.
- The clinical forms use pseudonyms.
- With external providers, the prompt contains only the format specification, the scenario and the language.
  Using external providers in the clinical study depends on specific consent.
- Fictitious test data are flagged (`FICTICIO.txt`), and the analysis refuses to write them to
  `resultados_tese/`.
- Generated stories must be reviewed by specialists before any use with children.

License: restricted academic use.
