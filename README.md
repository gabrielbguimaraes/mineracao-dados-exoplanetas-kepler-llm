# Mineração de Dados e Análise de Similaridade e Outliers em Perfis Físicos de Exoplanetas da Missão Kepler com Apoio de LLM

Projeto Final Individual da disciplina de **Mineração de Dados** (**6º DSM — FATEC São José dos Campos**).  
**Aluno:** João Gabriel Barros Guimarães

---

## Pergunta Principal da Análise

> *"Quais exoplanetas apresentam perfis físicos e orbitais mais semelhantes entre si e quais corpos celestes se destacam como outliers extremos em termos de temperatura, raio planetário e período orbital dentro do catálogo?"*

---

## Dataset e Governança de Dados

- **Fonte primária:** [NASA Exoplanet Archive — Cumulative KOI Table (TAP API)](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_prad,koi_teq,koi_insol,koi_steff,koi_srad+from+cumulative&format=csv)
- **Referência Kaggle:** [Kepler Exoplanet Search Results (NASA)](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results)
- **Arquivo local reproduzível:** `data/kepler_koi.csv` (baixado automaticamente pela função `load_or_download_dataset` caso `data/cumulative.csv` não exista na pasta).
- **Privacidade (LGPD / PII):** a base é **100% pública e científica**, contendo apenas medições astrofísicas de estrelas e exoplanetas da missão espacial Kepler, **sem nenhum dado pessoal identificável (PII)**.

---

## Regra de Ouro e Arquitetura do Pipeline

**A LLM não substitui a mineração de dados.**  
Todo o pré-processamento, limpeza, transformação logarítmica, padronização (`StandardScaler`), detecção de outliers (**IQR** e **Isolation Forest**) e cálculo da matriz de **Distância Euclidiana** são executados exclusivamente em Python (`src/pipeline.py` e `projeto_final_kepler_llm.ipynb`).

O arquivo CSV bruto **nunca** é enviado para a LLM. Apenas um resumo numérico estruturado (`outputs/resumo_mineracao.txt`) é enviado no final via API do Google Gemini (`google-genai`), com chave carregada exclusivamente de `.env`.

### Etapas e Técnicas Aplicadas
1. **Entendimento dos Dados:** auditoria dos **9.564 registros** do catálogo KOI (`4.839 FALSE POSITIVE`, `2.748 CONFIRMED`, `1.977 CANDIDATE`) e filtragem para `koi_disposition == "CONFIRMED"` (**2.748 registros**).
2. **Qualidade e Preparação:** verificação de duplicidades por `kepoi_name` (preservando `kepid` repetidos de sistemas multiplanetários), remoção de 2 registros com valores ausentes (`NaN`) nas variáveis centrais e validação de positividade (`> 0`), resultando em **2.746 exoplanetas confirmados** (`99,93%` mantidos).
3. **Seleção de Atributos:** identificadores (`kepid`, `kepoi_name`, `kepler_name`) separados apenas para rotulagem; 5 atributos numéricos físicos centrais: `koi_period`, `koi_prad`, `koi_teq`, `koi_insol` e `koi_steff`.
4. **Transformação e Padronização:** transformação `log10` em `koi_period`, `koi_prad` e `koi_insol` (reduzindo assimetrias de `7,52`, `8,80` e `18,94` para `0,25`, `1,04` e `-0,26`), seguida de `StandardScaler` nas 5 dimensões.
5. **Detecção de Outliers:** comparação entre **IQR** (univariado nos dados originais) e **Isolation Forest** (`n_estimators=200`, `contamination=0.05`, `random_state=42` no espaço padronizado).
6. **Similaridade e Centróide:** cálculo de **3.768.885 pares** via matriz de Distância Euclidiana no espaço padronizado (`dist > 0`), identificação dos Top 5 pares mais semelhantes e dos Top 5 corpos mais afastados do centróide geral.
7. **Visualizações e Resumo:** geração de 3 gráficos em `outputs/figuras/` e exportação de `outputs/resumo_mineracao.json` e `outputs/resumo_mineracao.txt`.
8. **Integração LLM + Avaliação Crítica:** envio do resumo estruturado para a API Google Gemini (`outputs/prompt_llm.txt` → `outputs/resposta_llm.md`) seguido de auditoria factual rigorosa dos 5 pontos exigidos pela disciplina.

---

## Principais Resultados Numéricos

### Resumo de Limpeza e Outliers
| Métrica | Resultado |
|---|---:|
| Total bruto no catálogo KOI | 9.564 |
| Exoplanetas `CONFIRMED` (pré-limpeza) | 2.748 |
| Exoplanetas `CONFIRMED` (pós-limpeza) | **2.746** |
| Outliers IQR (≥ 1 variável) | **888** (32,34%) |
| Outliers IQR (≥ 2 variáveis) | 180 |
| Outliers IQR (≥ 3 variáveis) | 15 |
| Outliers Isolation Forest (`contamination=0.05`) | **138** (5,03%) |
| Interseção (IQR ∩ Isolation Forest) | **133** (**96,38%** dos outliers do Isolation Forest) |

### Top 5 Pares de Exoplanetas Mais Semelhantes (Distância Euclidiana > 0)
| Rank | Dist. Euclidiana | Planeta A | Planeta B | Período (d) | Raio (R⊕) | Teq (K) | Insolação (S⊕) | Teff Estelar (K) |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | **0,011863** | Kepler-245 e (`K00869.04`) | Kepler-305 e (`K01563.03`) | 3,22 / 3,21 | 1,69 / 1,70 | 998 / 1000 | 234,93 / 236,11 | 5103 / 5103 |
| 2 | **0,030985** | Kepler-236 b (`K00817.02`) | Kepler-353 c (`K02036.01`) | 8,30 / 8,41 | 1,82 / 1,80 | 469 / 472 | 11,39 / 11,71 | 3747 / 3757 |
| 3 | **0,036703** | Kepler-380 b (`K02333.01`) | Kepler-402 b (`K02722.03`) | 3,93 / 4,03 | 1,20 / 1,21 | 1317 / 1311 | 711,45 / 699,45 | 6038 / 6052 |
| 4 | **0,037354** | Kepler-308 c (`K01593.02`) | Kepler-1334 b (`K02745.01`) | 15,38 / 15,65 | 2,14 / 2,18 | 714 / 710 | 61,61 / 60,08 | 5896 / 5896 |
| 5 | **0,038683** | Kepler-834 b (`K01404.01`) | Kepler-186 d (`K00571.02`) | 13,32 / 13,34 | 1,26 / 1,29 | 378 / 379 | 4,83 / 4,87 | 3751 / 3751 |

### Top 5 Outliers Mais Extremos (Isolation Forest)
| Rank | Planeta (`kepoi_name`) | `iso_score` | Período (d) | Raio (R⊕) | Teq (K) | Insolação (S⊕) | Teff* (K) | Variáveis IQR |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **Kepler-13 b** (`K00013.01`) | -0,159288 | 1,7636 | 21,42 | 3559 | 37.958,27 | 9107 | `prad`, `teq`, `insol`, `steff` |
| 2 | **Kepler-1517 b** (`K03728.01`) | -0,135460 | 5,5461 | 22,27 | 2336 | 7.027,09 | 7358 | `prad`, `teq`, `insol`, `steff` |
| 3 | **Kepler-167 e** (`K00490.02`) | -0,113529 | 1071,2326 | 9,27 | 129 | 0,07 | 4799 | `period`, `prad` |
| 4 | **Kepler-1171 b** (`K02276.01`) | -0,113275 | 1,4426 | 2,67 | 2700 | 12.557,23 | 7216 | `teq`, `insol`, `steff` |
| 5 | **Kepler-1649 c** (`K03138.02`) | -0,103870 | 19,5353 | 0,53 | 161 | 0,16 | 2703 | `steff` |

### Top 5 Mais Afastados do Centróide Geral
1. **Kepler-13 b** (`K00013.01`) — `dist = 10,4227`
2. **Kepler-1547 b** (`K04072.01`) — `dist = 7,4026` (`P = 0,693 d`, `Teq = 3186 K`, `Insol = 24.240,83 S⊕`)
3. **Kepler-1517 b** (`K03728.01`) — `dist = 6,6449`
4. **Kepler-1171 b** (`K02276.01`) — `dist = 6,4698`
5. **Kepler-1115 b** (`K02138.01`) — `dist = 6,4174` (`Teff* = 9565 K`, estrela hospedeira mais quente do conjunto)

### Visualizações Geradas
![Raio vs Temperatura e Outliers](outputs/figuras/fig1_raio_temperatura_outliers.png)
![Distribuições e Outliers IQR](outputs/figuras/fig2_distribuicoes_iqr.png)
![Similaridade PCA 2D e Distância ao Centróide](outputs/figuras/fig3_similaridade_pares_e_centroide.png)

---

## Síntese da Avaliação Crítica (5 Pontos da Disciplina)

1. **Acurácia da LLM sobre os números:** o projeto está configurado para **`gemini-3.8-flash`** no `.env` / `.env.example` (durante a execução registrada, a API retornou `504 DEADLINE_EXCEEDED` para `gemini-3.8-flash` e acionou automaticamente o fallback resiliente para `gemini-3.5-flash-lite`). A resposta reproduziu corretamente `N = 2.746`, `888` outliers IQR, `138` outliers Isolation Forest, os Top 5 pares semelhantes e os valores extremos de `Kepler-13 b`, `Kepler-1517 b`, `Kepler-167 e` e `Kepler-1115 b`, mas apresentou um erro aritmético pontual corrigido na Seção 8 (`93,38%` / `9` exclusivos citados pela LLM contra **`96,38%`** / **`5`** exclusivos calculados pelo Python).
2. **Alucinação ou extrapolação:** não inventou planetas ou medições externas, mas na Seção 3 trocou o rank de `Kepler-167 e` (`#3` no Isolation Forest, listado como `#5`) e omitiu o real `#5` (`Kepler-1649 c`).
3. **Coerência astrofísica:** as interpretações de regimes (Júpiter ultra-quente, planetas sob fotoevaporação, gigante frio de longo período, sub-Netunos/super-Terras em torno de anãs K/M) são consistentes com o catálogo Kepler.
4. **Explicações alternativas (viés observacional):** o método de trânsito do Kepler favorece fortemente períodos curtos (maior probabilidade geométrica e mais trânsitos na janela de ~4 anos) e raios maiores (maior razão sinal-ruído), além de depender de modelos estelares que podem introduzir incertezas nos raios planetários estimados.
5. **Conclusão:** a combinação de transformação logarítmica, `StandardScaler`, IQR, Isolation Forest e Distância Euclidiana responde de forma robusta à pergunta principal, enquanto a LLM agrega interpretação rápida desde que submetida à auditoria humana dos dados.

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
        ├── fig1_raio_temperatura_outliers.png
        ├── fig2_distribuicoes_iqr.png
        └── fig3_similaridade_pares_e_centroide.png
```

---

## Como Reproduzir

1. **Clonar o repositório:**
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
   *(Ou com `uv`: `uv venv .venv --python 3.11` e `uv pip install -r requirements.txt`.)*

3. **Configurar variáveis de ambiente (nunca commitar `.env`):**
   ```bash
   cp .env.example .env
   ```
   Preencha `GEMINI_API_KEY` com sua chave do Google AI Studio.

4. **Executar o notebook completo:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace projeto_final_kepler_llm.ipynb
   ```
   Ou abra `projeto_final_kepler_llm.ipynb` no Jupyter / VS Code e execute todas as células.
