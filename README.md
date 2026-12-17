
# Classificando o Desempenho na Redação do ENEM 2023: Desigualdade Socioeconômica e Machine Learning




## 📌 Visão Geral do Projeto

O **Exame Nacional do Ensino Médio (ENEM)** é a principal porta de entrada para o ensino superior no Brasil. A prova de Redação, avaliada de 0 a 1.000 pontos, é um dos componentes mais decisivos do exame. Paralelamente, o desempenho educacional no país é fortemente influenciado por disparidades sociais estruturais.

O objetivo primário deste projeto foi **construir, avaliar e otimizar um pipeline de Aprendizado de Máquina (AM)** capaz de **classificar** se um candidato alcançará uma nota **igual ou superior a 700 pontos** na Redação do ENEM 2023 (`Target = 1` vs. `Target = 0`), utilizando **exclusivamente informações socioeconômicas** fornecidas no momento da inscrição.

Além de desenvolver e comparar modelos de classificação, a pesquisa analisou sistematicamente como escolhas de **pré-processamento de dados** (encoding, escalonamento, balanceamento de classes e redução de dimensionalidade) impactam o desempenho estatístico de diferentes algoritmos matemáticos na tarefa de classificação binária.

---

## 📊 Coleta, Limpeza e Preparação dos Dados

### 1. Fonte dos Dados

- **Fonte Original:** Microdados do ENEM 2023 disponibilizados pelo INEP (Instituto Nacional de Estudos e Pesquisas Educacionais Anísio Teixeira).
- **Volume Bruto:** 3.933.955 registros e 51 colunas (26 numéricas e 25 categóricas).

### 2. Filtragem do Público de Interesse

Para garantir a validade da análise e focar nos estudantes que efetivamente realizaram o exame:

- Mantidos apenas os candidatos presentes com redação válida (`TP_STATUS_REDACAO == 1` e `NU_NOTA_REDACAO` não nula).
- Candidatos ausentes ou com redação anulada foram desconsiderados.
- **Dataset Filtrado:** 2.704.814 candidatos válidos (representando uma remoção de 31,2% dos registros brutos).

### 3. Amostragem Estratificada

Para permitir avaliações de alta complexidade e testes de hiperparâmetros/pipelines sem estouro de memória computacional:

- Foram extraídas **amostras estratificadas** (50.000 instâncias na Entrega 2 e 10.000 na Entrega Final).
- A amostragem manteve estritamente o desbalanceamento real da variável alvo: **61,5% Nota < 700 (Classe 0)** e **38,5% Nota ≥ 700 (Classe 1)**.

### 4. Prevenção de *Data Leakage*

- As notas das 5 competências da redação (`NU_NOTA_COMP1` a `NU_NOTA_COMP5`) e as notas das demais áreas de conhecimento (Matemática, Linguagens, Ciências Humanas e da Natureza) foram **removidas** da modelagem para evitar vazamento de dados (*data leakage*).
- A variável de município (`CO_MUNICIPIO_RESIDENCIA`), devido à alta cardinalidade (> 5.000 valores únicos), foi tratada no nível de unidade federativa (`SG_UF_RESIDENCIA`).

---

## 🔎 Análise Exploratória de Dados (EDA)

A EDA evidenciou a forte disparidade socioeconômica e demográfica no desempenho da redação:

- **Estatísticas Globais da Redação:** Média nacional de **644,71 pontos** (mediana: 620,0; desvio padrão: 175,26; variação: 40 a 1.000 pontos).
- **Renda Familiar (`Q006`):**
  - Candidatos da menor faixa de renda ("Nenhuma renda", Faixa A) obtiveram média de **563,6 pontos**.
  - Candidatos do topo da pirâmide ("Acima de R$ 26.400", Faixa Q) alcançaram média de **780,8 pontos** (disparidade superior a 217 pontos).
- **Tipo de Escola (`TP_ESCOLA`):**
  - Estudantes de escolas públicas obtiveram média de **620,5 pontos**.
  - Estudantes de escolas privadas obtiveram média de **769,5 pontos** (diferença de quase 150 pontos).
- **Cor/Raça (`TP_COR_RACA`):** Candidatos autodeclarados "Branca" e "Amarela" apresentaram médias superiores aos autodeclarados "Preta", "Parda" e "Indígena".
- **Escolaridade dos Pais & Sexo:** A maior instrução dos pais correlacionou-se positivamente com o desempenho dos alunos; candidatas do sexo feminino apresentaram distribuição de notas ligeiramente superior aos candidatos do sexo masculino.

---

## 🛠️ Engenharia de Features e Pipelines de Pré-processamento

A arquitetura do projeto foi estruturada de forma modular via `ImbPipeline` (do pacote `imblearn`) integrada com `ColumnTransformer` (scikit-learn), testando combinações sistemáticas das seguintes técnicas:

1. **Tratamento de Valores Ausentes:** Após a filtragem dos alunos válidos, as variáveis socioeconômicas não apresentaram *missing values*, descartando a etapa de imputação nos testes finais.
2. **Encoding Categórico:**
   - *OrdinalEncoder:* Aplicado às variáveis ordinais (escolaridade dos pais `Q001`/`Q002`, faixa de renda `Q006`, faixa etária).
   - *OneHotEncoder:* Aplicado às variáveis nominais (sexo, cor/raça, UF).
3. **Escalonamento/Normalização:** *StandardScaler*, *RobustScaler*, *MinMaxScaler* e *Sem Normalização*.
4. **Balanceamento de Classes:** *SMOTE* (geração sintética da classe minoritária), *RandomUnderSampler* (undersampling) e *Sem Balanceamento*.
5. **Redução de Dimensionalidade:** *PCA* (preservando 95% da variância), *SelectKBest* (15 melhores atributos via teste F) e *Sem Redução*.

---

## 🧪 Experimentos e Comparação de Algoritmos

A avaliação dos pipelines foi realizada através de **Validação Cruzada de 5 Folds**, rastreando a média e o desvio padrão do **F1-Score Ponderado** (métrica guia) e da **Acurácia**.

### Fase 1: Benchmark com KNN (144 combinações)

- **Baseline (KNN k=7, apenas OrdinalEncoder, sem escalonamento/balanceamento/redução):** F1-Score médio de **0,5088** (Acurácia: 0,6489).
- **Melhor Pipeline KNN:** `OneHotEncoder + StandardScaler + SMOTE + Sem Redução` → F1-Score médio de **0,5772** (ganho de +13,4% sobre a baseline).

### Fase 2: Avaliação Multi-Algoritmo (432 cenários via Busca Aleatória)

Foram avaliadas seis famílias de algoritmos ao longo de 432 combinações de pipelines para a tarefa de classificação:

| Modelo | F1-Score Médio | Sensibilidade ao Escalonamento | Comportamento com Redução de Dimensionalidade |
| :--- | :---: | :--- | :--- |
| **LightGBM** *(Campeão)* | **~0,685** | Baixa (Imune à variação de escala) | Prejudicado por PCA / SelectKBest |
| **Regressão Logística** | Alto (~0,675) | Média/Baixa | Desempenho excelente com OneHot puro |
| **Rede Neural (MLP)** | Alto (~0,670) | **Alta** (Exige `StandardScaler` para convergir) | Prejudicado por redução |
| **SVM Linear** | Médio (~0,665) | **Alta** (Instável sem padronização) | Prejudicado por redução |
| **Árvore de Decisão** | Médio (~0,640) | Nula (Imune à variação de escala) | Sensível à redução |
| **Naive Bayes** | Baixo no baseline | Alta (Penalizado por multicolinearidade) | **Beneficiado exclusivamente pela aplicação de PCA** |

---

## 📈 Desempenho do Classificador Campeão (LightGBM)

- **Algoritmo:** LightGBM (otimizado via Busca Aleatória).
- **Métricas Globais:**
  - **F1-Score Ponderado Máximo:** **~0,685** (baixo desvio padrão).
  - **Área sob a Curva ROC (AUC-ROC):** **0,730** (Top 1) / 0,729 (Top 3).
- **Matriz de Confusão (Top 1 Pipeline):**
  - Verdadeiros Negativos (TN, Nota < 700): 1.550
  - Falsos Positivos (FP, classificados como ≥ 700, real < 700): 294
  - Falsos Negativos (FN, classificados como < 700, real ≥ 700): 611
  - Verdadeiros Positivos (TP, Nota ≥ 700): 545

---

## 💬 Discussão dos Resultados

1. **Impacto do Escalonamento Numérico:** Modelos de otimização de gradiente e de distância vetorial (MLP, SVM Linear, KNN) apresentaram baixos F1-scores e alta variância no baseline. A introdução do `StandardScaler` estabilizou a convergência matemática e reduziu significativamente o desvio padrão. Modelos baseados em árvores de decisão mantiveram-se imunes ao escalonamento.
2. **Multicolinearidade & Naive Bayes:** As variáveis de renda e escolaridade dos pais são altamente correlacionadas. A premissa de independência do Naive Bayes foi violada no baseline, reduzindo a capacidade de classificação do modelo. A aplicação do **PCA** criou componentes ortogonais independentes, "resgatando" o desempenho do Naive Bayes.
3. **Densidade das Features Socioeconômicas:** Para os demais classificadores, a redução de dimensionalidade degradou o desempenho da classificação, demonstrando que a eliminação de atributos reduz informações valiosas sobre o perfil socioeconômico do candidato.
4. **Trade-off do SMOTE:** O balanceamento sintético via SMOTE elevou a taxa de captura de alunos com nota ≥ 700 (aumentando o F1-Score geral), porém gerou ruído matemático que reduziu a Acurácia absoluta e elevou a taxa de Falsos Positivos.

---

## 🎯 Conclusões e Implicações Práticas

- **Modelos Baseados em Árvores vs. Lineares:** O LightGBM destacou-se por capturar relações não-lineares nativas entre as categorias de renda e escola. A Regressão Logística manteve desempenho próximo com baixíssimo custo computacional, evidenciando que o aumento da renda reflete quase monotonicamente na probabilidade de classificação em notas mais altas.
- **O Teto de Classificação de ~70%:** O melhor classificador atingiu um teto de acurácia próximo a 70% (AUC 0,730). Isso atesta que o perfil socioeconômico fornece uma base explicativa fortíssima para a separação das classes, mas que existem fatores subjetivos e externos não mapeados pelo questionário do INEP (motivação individual, dedicação, hábito de leitura, apoio escolar e saúde mental no dia do exame) que impedem uma separação perfeita entre os grupos.
- **Recomendações de Aplicação:**
  - **Políticas Públicas em Massa (Recomendado):** O modelo é adequado para apoiar o direcionamento de recursos educacionais coletivos (ex.: envio direcionado de materiais de apoio para escolas ou regiões com menor probabilidade estatística de classificação na faixa de altas notas).
  - **Decisões Individuais (Não Recomendado):** O modelo **não deve** ser utilizado para concessão individual de vagas ou bolsas de estudo, pois a taxa de erro de ~30% geraria injustiças e exclusões indevidas.

---

## 👥 Equipe do Projeto

- **Guilherme Barbosa de Sousa**
- **Igor Raphael Alves Varela**
- **Rodrigo de Andrade Neves**
- **Sofia Ribeiro de Santana**
- **Thiago Bernardo de Paula Alves**

**Instituição:** Centro de Informática (CIn) – Universidade Federal de Pernambuco (UFPE)  
**Disciplina:** CIN0144 / CIN044 – Aprendizado de Máquina e Ciência de Dados (2026.1)
