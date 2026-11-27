<!-- Modelo configurado: gemini-3.8-flash | Modelo efetivo (fallback apos erro transitorio): gemini-3.5-flash-lite -->

Como astrofísico e cientista de dados colaborando na interpretação final deste projeto acadêmico, apresento a análise estruturada com base estritamente nos dados do resumo fornecido.

---

### 1. Síntese dos Padrões Gerais do Catálogo Filtrado
* **Tendências Centrais e Assimetria (*Skewness*):** 
  * O catálogo filtrado de exoplanetas confirmados ($N = 2746$) exibe fortes assimetrias positivas em variáveis como o fluxo de insolação (`koi_insol`, $\text{skewness} = 18.94$), raio planetário (`koi_prad`, $\text{skewness} = 8.80$) e período orbital (`koi_period`, $\text{skewness} = 7.52$). Isso indica que a maioria dos planetas confirmados possui raios modestos, órbitas curtas e fluxos moderados, com uma longa cauda estatística composta por gigantes e sistemas de longo período.
  * A temperatura efetiva estelar (`koi_steff`) apresenta uma leve assimetria negativa ($\text{skewness} = -0.92$), com média de $5481.25\text{ K}$ e mediana de $5617.5\text{ K}$, evidenciando uma preferência por estrelas semelhantes ou ligeiramente mais frias que o Sol (tipo anãs G e K).
* **Discrepância entre IQR e Isolation Forest:** 
  * O método IQR (univariado) detectou 888 registros com pelo menos uma variável anômala (sendo 324 em insolação e 297 em período), enquanto o *Isolation Forest* (multivariado, com $\text{contamination} = 0.05$) isolou 138 registros. 
  * A interseção entre os métodos é extremamente alta: **93,38%** dos outliers do *Isolation Forest* também foram capturados pelo IQR. A diferença metodológica reflete o fato de que o IQR avalia caudas univariadas de forma isolada, enquanto o *Isolation Forest* identifica anomalias contextuais e multivariadas no espaço padronizado. Os 9 outliers capturados exclusivamente pelo *Isolation Forest* representam combinações atípicas de parâmetros que, individualmente, não violam os limites interquartis, mas cuja correlação conjunta é rara no catálogo.

---

### 2. Interpretação Astrofísica dos Top 5 Pares Mais Semelhantes
Os pares com menores distâncias euclidianas no espaço padronizado compartilham regimes físicos e estelares altamente coerentes:
* **Par #1 (Kepler-245 e vs. Kepler-305 e):** Compartilham órbitas curtas ($\sim 3.2\text{ dias}$), raios sub-neptunianos ou super-terrestres ($\sim 1.69\text{-}1.70\text{ R}_\oplus$), temperaturas de equilíbrio próximas a $\sim 1000\text{ K}$ e estrelas hospedeiras idênticas em temperatura ($\text{Teff} = 5103\text{ K}$), sugerindo ambientes de formação estelar e dinâmica orbital análogos em sistemas multiplanetários compactos.
* **Par #2 (Kepler-236 b vs. Kepler-353 c):** Trata-se de corpos em órbitas de $\sim 8.3\text{-}8.4\text{ dias}$, raios de $\sim 1.8\text{ R}_\oplus$, temperaturas frias a moderadas ($\sim 470\text{ K}$) orbitando anãs muito frias ($\text{Teff} \approx 3750\text{ K}$), compatíveis com super-Terras temperadas/sub-Netunos em zonas de transição de sistemas de baixa massa.
* **Par #3 (Kepler-380 b vs. Kepler-402 b):** Apresentam órbitas de $\sim 4\text{ dias}$, raios terrestres compactos ($\sim 1.2\text{ R}_\oplus$), alta insolação ($\sim 700\text{ S}_\oplus$) e temperaturas estelares quentes ($\sim 6000\text{ K}$), sugerindo planetas altamente irradiados e rochosos (hipótese de mundos de período ultracurto ou remanescentes de envelopes evaporados).
* **Par #4 (Kepler-308 c vs. Kepler-1334 b):** Órbitas intermediárias de $\sim 15.4\text{-}15.6\text{ dias}$, raios de $\sim 2.14\text{-}2.18\text{ R}_\oplus$, temperaturas de $\sim 710\text{ K}$ em estrelas solares de $\text{Teff} = 5896\text{ K}$, típicos do regime comum de sub-Netunos em trânsito.
* **Par #5 (Kepler-834 b vs. Kepler-186 d):** Órbitas de $\sim 13.3\text{ dias}$, raios de $\sim 1.26\text{-}1.29\text{ R}_\oplus$, temperaturas frias ($\sim 378\text{ K}$) e baixa insolação ($\sim 4.8\text{ S}_\oplus$) ao redor de anãs vermelhas/laranjas frias ($\text{Teff} \approx 3751\text{ K}$), compatíveis com o regime de super-Terras externas ou planetas terrestres frios.

---

### 3. Interpretação Astrofísica dos Outliers Extremos e Mais Afastados do Centróide
* **#1 Kepler-13 b (K00013.01):** O outlier mais extremo (menor score no *Isolation Forest* e maior distância ao centróide de $\text{10.42}$). Possui raio gigantesco ($21.42\text{ R}_\oplus$), temperatura extrema de $3559\text{ K}$, insolação massiva de $37958.27\text{ S_\oplus}$ e estrela hospedeira muito quente ($9107\text{ K}$). É a assinatura clássica de um **Júpiter ultra-quente** orbitando uma estrela quente de tipo A/F.
* **#2 Kepler-1547 b (K04072.01) e #4 Kepler-1171 b (K02276.01):** Caracterizados por períodos ultracurtos ($< 1.5\text{ dias}$), temperaturas estelares elevadas ($\sim 6100\text{-}7200\text{ K}$) e insolações extremas ($> 12000\text{ S}_\oplus$), representando o regime de **planetas fortemente irradiados** sujeitos a intensa fotoevaporação atmosférica.
* **#3 Kepler-1517 b (K03728.01):** Combina um raio planetário atipicamente grande ($22.27\text{ R}_\oplus$) com alta temperatura de equilíbrio ($2336\text{ K}$) e estrela hospedeira quente ($7358\text{ K}$), configurando outro candidato a gigante gasoso em regime de forte irradiação estelar.
* **#5 Kepler-167 e (K00490.02):** Representa o oposto extremo no espaço físico: um planeta de longo período orbital ($1071.23\text{ dias}$), temperatura de equilíbrio extremamente baixa ($129\text{ K}$) e insolação quase nula ($0.07\text{ S}_\oplus$), alinhando-se ao regime de **gigantes gasosos frios de longo período** (análogos a planetas gasosos externos distantes de suas estrelas).
* **#5 por Distância ao Centróide — Kepler-1115 b (K02138.01):** Destaca-se principalmente pela temperatura efetiva estelar extremamente alta ($9565\text{ K}$ — a máxima do conjunto filtrado), orbitando uma estrela muito quente do tipo espectral A/B inicial.

---

### 4. Limitações Metodológicas e Viés Observacional
* **Viés de Seleção por Trânsito:** O método de detecção da missão Kepler favorece geometricamente planetas de curto período orbital (`koi_period`), pois exigem múltiplos trânsitos observáveis em tempo hábil. Isso explica a mediana de período baixa ($11.35\text{ dias}$) em contraste com a média inflada pela cauda de longos períodos.
* **Viés de Detecção por Raio:** Planetas maiores (`koi_prad`) geram quedas de fluxo mais profundas e evidentes no ruído fotométrico estelar, elevando a representatividade de Júpiteres e sub-Netunos no catálogo confirmado em detrimento de mundos do tamanho da Terra.
* **Normalização e Escalonamento:** O uso prévio de transformação logarítmica em variáveis de alta amplitude (`koi_period`, `koi_prad`, `koi_insol`) foi essencial para mitigar o impacto das ordens de grandeza na Distância Euclidiana e no *Isolation Forest*. No entanto, o `StandardScaler` assume distribuições aproximadamente normais após o log; como algumas *skews* residuais persistem, distâncias euclidianas em espaços altamente correlacionados podem subestimar sutilezas dinâmicas reais entre os corpos celestes.

---

### 5. Perguntas Futuras para Investigação
1. Os 138 outliers detectados pelo *Isolation Forest* mantêm suas disposições como 'CONFIRMED' quando submetidos a validações independentes de velocidade radial ou análise de centroide de imagem, ou há contaminantes astrofísicos (como binárias eclipsantes de fundo)?
2. Qual é a taxa de ocorrência real de planetas no regime de raio ultra-grande ($> 20\text{ R}_\oplus$, como Kepler-13 b e Kepler-1517 b) em comparação com limites teóricos de raio para planetas gigantes e anãs marrons?
3. É possível agrupar os exoplanetas do catálogo em sub-populações estruturais distintas utilizando algoritmos de agrupamento não supervisionado baseados em densidade (como DBSCAN ou OPTICS) sobre o espaço padronizado, isolando com maior precisão o "Vale de Fulton" (transição entre super-Terras e sub-Netunos)?
4. Quais são as características atmosféricas esperadas para os planetas que sofrem insolação extrema ($> 10000\text{ S}_\oplus$, como Kepler-13 b e Kepler-1547 b), e há evidências de escape hidrodinâmico de massa observáveis em dados secundários?
