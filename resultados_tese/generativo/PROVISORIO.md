# Saídas PROVISÓRIAS — não usar na tese

Geradas em 2026-11-29 com as predições da rodada SMOKE do preditivo
(`resultados_tese/preditivo/smoke/predicoes_teste.csv`, explicador finite_difference), 1 registro por
estrato, Ollama qwen2.5:7b-instruct na CPU (a GPU estava ocupada pela etapa CEFC) e páginas pelo
renderizador offline. Servem para conferir o formato dos arquivos. Serão substituídas pela execução
definitiva (predicoes_teste.csv definitivo; qwen2.5:14b-instruct e 7b; SDXL-Turbo; 3 por estrato):

    python -m protea_m experimento --predicoes resultados_tese/preditivo/predicoes_teste.csv \
           --provedores-texto ollama:qwen2.5:14b-instruct ollama:qwen2.5:7b-instruct
