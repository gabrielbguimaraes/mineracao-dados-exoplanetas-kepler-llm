<!-- Modelo configurado: gemini-3.8-flash | Modelo efetivo (fallback apos erro transitorio): gemini-3.5-flash-lite -->

Olá, banca! Como cientista de dados e comunicador científico, apresento os resultados do pipeline "Caça aos Gêmeos da Terra", que analisou o catálogo Kepler da NASA com 2746 exoplanetas confirmados após a limpeza.

### 1. Os Gêmeos da Terra
Comparando nossa Terra (1,0× Terra, 15 °C, 365,25 dias) via distância euclidiana, o grande campeão como nosso gêmeo #1 é o **Kepler-452 b** (tamanho=1,09× Terra, temperatura=-53,15 °C, ano=384,85 dias). Os **Top 5** completam-se com: 
- #2 **Kepler-1536 b** (2,89× Terra, -107,15 °C, 364,75 dias);
- #3 **Kepler-1600 b** (2,96× Terra, -64,15 °C, 386,37 dias);
- #4 **Kepler-289 e** (2,94× Terra, 12,85 °C, 330,07 dias);
- #5 **Kepler-1634 b** (4,27× Terra, 8,85 °C, 374,88 dias). 

Além disso, o par de exoplanetas mais parecido entre si na base é formado por **Kepler-115 b** (1,24× Terra, 1215,85 °C, 2,4 dias) e **Kepler-1438 b** (1,24× Terra, 1216,85 °C, 2,32 dias), com uma micro-distância de 0,003036.

### 2. Mundos Extremos (Outliers)
Para identificar anomalias, rodamos algoritmos de machine learning. O método IQR apontou 525 outliers (sendo 230 em tamanho, 74 em temperatura e 297 no ano), enquanto o Isolation Forest marcou 138 mundos extremos (100% deles confirmados também na interseção com o IQR). Os **3 mundos mais distantes do centróide geral** foram:
- #1 **Kepler-470 b** (tamanho=77,76× Terra, temperatura=1211,85 °C, ano=24,67 dias, dist=22,07);
- #2 **Kepler-167 e** (tamanho=9,27× Terra, temperatura=-144,15 °C, ano=1071,23 dias, dist=18,64);
- #3 **Kepler-1704 b** (tamanho=10,81× Terra, temperatura=-50,15 °C, ano=988,88 dias, dist=17,23).

### 3. Insight Rápido para a Apresentação
Os números do catálogo Kepler revelam que a mediana da duração do ano dos exoplanetas é de apenas 11,36 dias, evidenciando um forte viés de detecção técnica voltado para planetas extremamente próximos de suas estrelas. Isso demonstra que encontrar verdadeiros gêmeos da Terra ainda é uma raridade estatística em meio a mundos de órbitas ultra-curtas. Obrigado!
