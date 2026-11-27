# Caça aos Gêmeos da Terra: Mineração de Dados em Exoplanetas da Missão Kepler com Apoio de LLM

Projeto Final Individual da disciplina de **Mineração de Dados** (**6º DSM — FATEC São José dos Campos**).  
**Aluno:** João Gabriel Barros Guimarães

---

## Pergunta Principal da Análise

> *"Entre os exoplanetas reais já confirmados pela NASA, quais são os 'gêmeos' mais parecidos com a Terra em tamanho, temperatura e duração do ano — e quais são os mundos extremos (outliers) que fogem completamente desse padrão?"*

---

## Abordagem em Escala Humana e Regras do Projeto

Para tornar os achados intuitivos e diretos para uma apresentação de TI, todas as variáveis astronômicas foram convertidas para métricas do cotidiano:
- **`tamanho_terras`** (`koi_prad`): tamanho comparado à Terra (`1,0` = tamanho da Terra).
- **`temp_celsius`** (`koi_teq - 273,15`): temperatura média de equilíbrio em **Graus Celsius (°C)**.
- **`duracao_ano_dias`** (`koi_period`): duração de um ano no planeta em **dias terrestres**.

**Referência utilizada:** `"Terra (Referência)"` = **`1,0× Terra`**, **`15,0 °C`** e **`365,25 dias`** (marcada com `is_referencia = True` para não distorcer médias, medianas ou o `fit` do `StandardScaler`).

**Regra de ouro:** a LLM **não** substitui a mineração de dados. Todo o pré-processamento, padronização (`StandardScaler`), detecção de outliers (**IQR** e **Isolation Forest**) e cálculo de **Distância Euclidiana** ocorrem exclusivamente em Python. A LLM recebe **apenas** o resumo estruturado (`outputs/resumo_mineracao.txt`) via API do Google Gemini (`google-genai`), com chave carregada via `.env`.

**Dataset:** `data/kepler_koi.csv` (NASA Exoplanet Archive — Cumulative KOI Table / [Kaggle Mirror](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results)), base 100% pública e científica, **sem dados pessoais identificáveis (PII)**.

---

## Principais Resultados Encontrados

### Escopo e Panorama Geral (2.746 Exoplanetas Confirmados)
- **Catálogo bruto KOI:** `9.564` registros (`4.839 FALSE POSITIVE`, `2.748 CONFIRMED`, `1.977 CANDIDATE`).
- **Após filtro `CONFIRMED` e limpeza:** **`2.746` exoplanetas confirmados** (`99,93%` mantidos; `2` removidos por `NaN`).
- **Planeta típico (mediana do catálogo):** **`2,16× Terra`**, **`503,85 °C`** e ano de apenas **`11,36 dias`** — bem diferente da Terra (`1,0× Terra`, `15 °C`, `365,25 dias`).

### Top 5 "Gêmeos da Terra" (Menor Distância Euclidiana Padronizada)
| Rank | Exoplaneta (`kepoi_name`) | Distância até a Terra | Tamanho (× Terra) | Temperatura (°C) | Duração do Ano (dias) |
|---:|---|---:|---:|---:|---:|
| — | **Terra (Referência)** | **0,0000** | **1,00** | **15,00** | **365,25** |
| **1** | **Kepler-452 b** (`K07016.01`) | **0,3916** | **1,09** | **-53,15** | **384,85** |
| **2** | **Kepler-1536 b** (`K03975.01`) | 0,6425 | 2,89 | -107,15 | 364,75 |
| **3** | **Kepler-1600 b** (`K04385.02`) | 0,7177 | 2,96 | -64,15 | 386,37 |
| **4** | **Kepler-289 e** (`K01353.03`) | 0,8439 | 2,94 | 12,85 | 330,07 |
| **5** | **Kepler-1634 b** (`K05581.01`) | 0,9759 | 4,27 | 8,85 | 374,88 |

### Par de Exoplanetas Mais Semelhante Entre Si
- **Kepler-115 b** (`K00159.02`: `1,24× Terra`, `1.215,85 °C`, `2,40 dias`) vs. **Kepler-1438 b** (`K03141.01`: `1,24× Terra`, `1.216,85 °C`, `2,32 dias`) — **Distância Euclidiana = `0,003036`**.

### Mundos Extremos (IQR vs. Isolation Forest e Centróide Geral)
- **Outliers IQR (≥ 1 variável):** **`525`** (`230` em tamanho, `74` em temperatura e `297` em duração do ano).
- **Outliers Isolation Forest (`contamination=0,05`):** **`138`** (`100%` também capturados pelo IQR).
- **Top 3 mundos mais distantes do centróide geral:**
  1. **Kepler-470 b** (`K00129.01`) — `dist = 22,0745` (`77,76× Terra`, `1.211,85 °C`, `24,67 dias`)
  2. **Kepler-167 e** (`K00490.02`) — `dist = 18,6457` (`9,27× Terra`, `-144,15 °C`, `1.071,23 dias`)
  3. **Kepler-1704 b** (`K00375.01`) — `dist = 17,2352` (`10,81× Terra`, `-50,15 °C`, `988,88 dias`)

### Visualizações Geradas
![Mapa Físico dos Exoplanetas e Zoom nos Gêmeos da Terra](outputs/figuras/fig1_mapa_gemeos_terra.png)
![Distribuições em Escala Humana e IQR](outputs/figuras/fig2_distribuicoes_iqr.png)
![Ranking Top 10 Gêmeos da Terra](outputs/figuras/fig3_ranking_similaridade_terra.png)

---

## Avaliação Crítica do Uso da LLM

A resposta real gerada via API Gemini ([outputs/resposta_llm.md](outputs/resposta_llm.md)) utilizou **exclusivamente** os números presentes em [outputs/resumo_mineracao.txt](outputs/resumo_mineracao.txt), mantendo extensão entre 250 e 350 palavras e **zero alucinações** (todos os valores dos Top 5 Gêmeos da Terra, par mais semelhante, IQR, Isolation Forest e Top 3 extremos foram conferidos contra [outputs/resumo_mineracao.json](outputs/resumo_mineracao.json)). Além disso, os dados evidenciam o **viés observacional do método de trânsito do telescópio Kepler**, que detecta com mais facilidade planetas grandes em órbitas muito curtas (mediana de `11,36 dias`).

---

## Estrutura do Projeto

```text
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── projeto_final_kepler_llm.ipynb
├── src/
│   ├── __init__.py
│   └── pipeline.py
├── data/
│   └── kepler_koi.csv
└── outputs/
    ├── resumo_mineracao.json
    ├── resumo_mineracao.txt
    ├── prompt_llm.txt
    ├── resposta_llm.md
    └── figuras/
        ├── fig1_mapa_gemeos_terra.png
        ├── fig2_distribuicoes_iqr.png
        └── fig3_ranking_similaridade_terra.png
```

---

## Como Reproduzir Rapidamente

1. **Clonar e entrar no repositório:**
   ```bash
   git clone https://github.com/gabrielbguimaraes/mineracao-dados-exoplanetas-kepler-llm.git
   cd mineracao-dados-exoplanetas-kepler-llm
   ```

2. **Criar ambiente virtual e instalar dependências:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configurar variáveis de ambiente (nunca commitar `.env`):**
   ```bash
   cp .env.example .env
   ```
   Preencha `GEMINI_API_KEY` com sua chave do Google AI Studio.

4. **Executar o pipeline completo ou o notebook:**
   ```bash
   python src/pipeline.py
   # ou re-executar o notebook:
   jupyter nbconvert --to notebook --execute --inplace projeto_final_kepler_llm.ipynb
   ```
