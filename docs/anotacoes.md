# 1. Desafio
O desafio é promovido pelo Workshop de Computação Aplicada (WORCAP), do Programa de Pós-Graduação do Instituto Nacional de Pesquisas Espaciais (INPE).

Precisamos construir um modelo de Machine Learning capaz de prever a precipitação média do mês seguinte sobre a América do Sul, usando dados atmosféricos mensais da reanálise ERA5.

Formalmente:

dado o estado atmosférico observado no mês M, prever a precipitação média do mês M+1 em cada ponto da grade.

A métrica oficial é:

RMSE (Root Mean Squared Error) entre a previsão e o valor observado, em mm/dia.

Quanto menor o RMSE, melhor.

Existe:

leaderboard público baseado em 2023;

leaderboard privado baseado em 2024.

Portanto, queremos evitar overfitting específico ao leaderboard público.

2. Dados

O treinamento cobre:

janeiro de 1940 a dezembro de 2022

O teste cobre:

janeiro de 2023 a dezembro de 2024

A grade possui:

301 latitudes;

261 longitudes;

resolução de 0,25°;

78.561 pontos de grade por mês;

domínio de aproximadamente 60°S a 15°N e 90°W a 25°W.

Variáveis disponíveis:

precipitação;

temperatura a 2 m;

cobertura de nuvens;

pressão à superfície;

umidade específica em 850 hPa;

umidade relativa em 850 hPa;

temperatura em 850 hPa;

geopotencial em 850 hPa;

vento zonal em 850 hPa;

vento meridional em 850 hPa.

Arquivos:

treino_tp.nc
treino_tp_alvo.nc
treino_cloud_cover.nc
treino_geopotential_850.nc
treino_rel_hum_850.nc
treino_shum_850.nc
treino_surface_pressure.nc
treino_t2.nc
treino_temperature_850.nc
treino_u_850.nc
treino_v_850.nc
teste_features.nc
sample_submission.csv


O target já está deslocado:

tp = xr.open_dataset("treino_tp.nc").tp
alvo = xr.open_dataset("treino_tp_alvo.nc").tp_alvo

X = tp.values[:-1]
y = alvo.values[:-1]


No teste_features.nc, o eixo time corresponde ao mês alvo, enquanto os campos atmosféricos correspondem ao mês anterior, indicado por time_origem.

A submissão tem:

id,tp_mm_day


O id já está pronto no sample_submission.csv e não deve ser reconstruído.

São exatamente:

1.885.464 previsões.

3. Nossa situação

Somos duas pessoas trabalhando simultaneamente.

Temos apenas aproximadamente 24 horas.

Temos dois notebooks já desenvolvidos e vamos anexá-los.

Queremos que você seja nosso líder técnico, ajudando a:

entender o que já temos;

detectar erros;

definir a estratégia;

dividir o trabalho;

priorizar experimentos;

comparar resultados;

decidir o que vale a pena rodar;

evitar desperdício de tempo.

Não queremos tentar dezenas de modelos.

Queremos descobrir os 3–6 experimentos com maior relação entre esforço e potencial de melhoria do RMSE.

4. Primeiro: analise nossos notebooks

Antes de sugerir qualquer arquitetura nova, analise os dois notebooks.

Para cada notebook, responda:

O que ele faz?

Qual é o pipeline?

Quais dados utiliza?

Como constrói X e y?

Qual é a validação?

Existe data leakage?

Existe desalinhamento temporal?

Existem problemas de memória?

Existem problemas de escala?

Existem features úteis?

Existem partes que devemos manter?

Existem partes que devemos remover?

O que está desperdiçando tempo?

O que tem potencial para melhorar o resultado?

Se houver algum erro crítico, diga claramente:

ERRO CRÍTICO — corrigir antes de qualquer experimento.

Não queremos reconstruir tudo desnecessariamente.

5. Divida o trabalho entre nós

Depois de analisar os notebooks, crie uma divisão explícita:

Pessoa A — Modelagem

Responsável por coisas como:

validação;

baselines;

engenharia de features;

modelos;

hiperparâmetros;

ensembles;

comparação de RMSE.

Pessoa B — Dados / Infraestrutura

Responsável por:

exploração dos .nc;

alinhamento temporal;

memória;

processamento;

geração de features;

visualizações;

mapas;

pipeline de submissão;

sanity checks.

Não precisa seguir exatamente essa divisão se, depois de analisar os notebooks, você identificar uma divisão melhor.

O importante é que:

não devemos fazer a mesma coisa em paralelo.

Para cada tarefa, diga:

quem faz;

o que faz;

resultado esperado;

quanto tempo deve gastar;

qual é o critério para parar.

6. Faça uma estratégia de 24 horas

Monte nosso plano de ataque.

Queremos algo como:

Hora 0–2

Diagnóstico + validação + baseline.

Hora 2–5

Experimentos rápidos.

Hora 5–10

Modelos principais.

Hora 10–15

Features / melhorias.

Hora 15–19

Ensemble / blending.

Hora 19–22

Treinamento final.

Hora 22–24

Submissão + verificações.

Mas ajuste completamente esses horários se a análise dos notebooks indicar outra estratégia.

Para cada período, diga:

Pessoa A faz X;

Pessoa B faz Y;

resultado esperado;

decisão baseada no resultado.

7. Validação temporal

Este é um dos pontos mais importantes.

Precisamos de uma validação que represente o máximo possível o cenário real:

treino: 1940–2022
teste: 2023–2024


Analise:

holdout temporal;

rolling window;

expanding window;

validação por anos;

validação por meses;

validação por estações;

validação em anos recentes.

Queremos evitar qualquer vazamento temporal.

Explique qual validação usar como principal e quais validações auxiliares usar para diagnosticar comportamento.

8. Baselines

Antes de modelos complexos, queremos calcular:

Baseline 1 — climatologia mensal

Para cada ponto da grade:

previsão(jan) = média dos janeiros históricos
previsão(fev) = média dos fevereiros históricos
...

Baseline 2 — persistência
previsão(M+1) = precipitação(M)

Baseline 3 — climatologia + persistência da anomalia

Por exemplo:

previsão(M+1)
=
climatologia(M+1)
+
anomalia(M)

Baseline 4 — médias móveis / memória temporal

Testar rapidamente:

lag 1;

lag 2;

lag 3;

lag 6;

lag 12;

média dos últimos meses;

anomalia do mês anterior.

Queremos saber o quanto cada baseline melhora ou piora em relação à climatologia.

9. Hipótese principal: prever anomalia

Queremos investigar seriamente:

precipitação = climatologia + anomalia


Em vez de fazer o modelo prever diretamente a precipitação.

Avalie:

como calcular a climatologia;

como calcular anomalias;

como evitar leakage;

se devemos usar climatologia 1940–2022;

se devemos excluir períodos específicos;

como reconstruir a precipitação final;

como validar.

Queremos saber se essa estratégia é promissora para generalização em 2023–2024.

10. Features

Analise features de:

Precipitação

lag 1;

lag 2;

lag 3;

lag 6;

lag 12;

média móvel;

acumulados;

anomalias;

climatologia.

Atmosfera

Para cada variável:

valor atual;

anomalia;

lag;

média móvel;

tendência.

Tempo

mês;

seno/cosseno do mês;

estação;

climatologia mensal.

Espaço

latitude;

longitude;

latitude/longitude transformadas;

distância do Equador;

geopotencial;

vizinhança;

gradientes;

médias espaciais.

Mas queremos priorização, não uma lista infinita.

Classifique:

🔴 testar imediatamente;

🟡 testar se sobrar tempo;

⚪ provavelmente ignorar.

11. Estratégias de modelagem

Compare:

A — Modelo independente por pixel

Cada ponto da grade tem seu próprio modelo.

B — Modelo global

Um único modelo recebe:

features atmosféricas
+
latitude
+
longitude
+
mês


e prevê a precipitação.

C — PCA / EOF

Reduzir o campo espacial e prever os principais componentes.

D — CNN / modelo espacial

Usar o campo completo como entrada.

E — Ensemble

Combinar previsões de modelos diferentes.

Para cada estratégia, avalie:

performance potencial;

tempo;

memória;

dificuldade;

risco;

probabilidade de conseguirmos terminar em 1 dia.

Não quero uma recomendação baseada apenas em "o modelo mais sofisticado é melhor".

Nosso objetivo é resultado por hora de trabalho.

12. Modelos que queremos considerar

Avalie:

Ridge;

Random Forest;

ExtraTrees;

HistGradientBoosting;

XGBoost;

LightGBM;

CatBoost;

redes neurais;

CNN.

Mas seja muito seletivo.

Se você concluir que devemos testar apenas 2 ou 3 modelos, diga isso.

Queremos evitar:

"testem todos esses modelos e comparem".

Precisamos de uma ordem clara:

1º teste → 2º teste → 3º teste → parar se não melhorar.

13. Questão espacial

A precipitação é um campo espacial.

Queremos entender se tratar os 78.561 pontos independentemente é uma perda importante.

Analise:

dependência espacial;

autocorrelação;

suavidade;

vizinhança;

Andes;

Amazônia;

costa;

regiões secas.

Avalie se devemos:

usar latitude/longitude;

usar features espaciais;

suavizar;

usar convoluções;

fazer downsampling;

usar PCA/EOF;

usar CNN.

Mas leve em consideração nosso limite de tempo.

14. Ensemble

Se tivermos, por exemplo:

modelo A
modelo B
climatologia
persistência


avalie:

pred_final =
w1*A +
w2*B +
w3*climatologia +
w4*persistência


Os pesos devem ser escolhidos exclusivamente usando validação histórica.

Queremos saber se blending pode produzir ganho de RMSE de maneira rápida e robusta.

15. Leaderboard público vs privado

O leaderboard público usa 2023.

O privado usa 2024.

Não queremos otimizar cegamente para 2023.

Quero que você analise como fazer validação histórica que simule melhor a mudança:

treino → futuro desconhecido


e que ajude a escolher uma solução robusta.

Não use o leaderboard público como validação principal se isso criar risco de overfitting.

16. Métricas

Além do RMSE global, calcule:

RMSE por mês;

RMSE por latitude;

RMSE por região;

bias médio;

correlação espacial;

erro em regiões muito chuvosas;

erro em regiões secas.

Queremos também mapas de:

verdade;

previsão;

erro;

anomalia.

Isso deve nos ajudar a descobrir onde o modelo está errando.

17. Código

Depois de definir a estratégia, forneça código modular.

Preferimos blocos independentes:

01_load_data
02_exploration
03_climatology
04_validation
05_features
06_baseline
07_model
08_evaluation
09_ensemble
10_submission


Use principalmente:

NumPy;

pandas;

xarray;

scikit-learn.

Use bibliotecas adicionais apenas se houver justificativa clara.

Priorize:

memória;

velocidade;

vetorização;

batches;

seeds;

checkpoints;

possibilidade de interromper e continuar.

Não queremos um notebook monolítico impossível de depurar.

18. Sanity checks da submissão

Antes de gerar a versão final, verificar:

exatamente 1.885.464 linhas;

mesmo conjunto de IDs do sample_submission.csv;

mesma ordem do sample;

nenhuma duplicata;

nenhum ID faltando;

nenhum NaN;

nenhuma previsão negativa, caso isso seja fisicamente inadequado;

valores extremos;

unidades em mm/dia;

alinhamento temporal;

dimensões corretas;

latitude correta;

longitude correta.

O id deve ser copiado do sample_submission.csv, não reconstruído.

19. Regra de decisão entre experimentos

Para cada experimento, registre:

Experimento	RMSE validação	Tempo	Memória	Ganho vs baseline	Decisão

Use uma lógica simples:

melhorou bastante → continuar;

melhorou pouco e custou muito → abandonar;

piorou → abandonar;

empatou mas é mais robusto/barato → considerar;

resultado estranho → investigar leakage ou bug antes de descartar.

Queremos tomar decisões com dados, não ficar apaixonados por uma arquitetura.

20. Nosso quadro de guerra

No final da análise, quero que você produza uma tabela assim:

Prioridade	Pessoa	Tarefa	Tempo	Dependência	Critério de sucesso
P0	A	...	1h	...	...
P0	B	...	1h	...	...
P1	A	...	2h	...	...

E também:

🔴 NÃO FAZER

Liste as coisas que parecem interessantes, mas que provavelmente desperdiçariam nosso tempo.

🟢 FAZER AGORA

As tarefas que devemos começar imediatamente.

🟡 FAZER SE SOBRAR TEMPO

Melhorias secundárias.

21. Regra mais importante

Temos 1 dia e somos duas pessoas.

Não queremos uma solução academicamente perfeita.

Queremos uma solução competitiva, robusta e que consigamos terminar e submeter.

Portanto:

seja pragmático;

seja crítico;

não invente complexidade;

não sugira 30 experimentos;

priorize ganho de RMSE por hora de trabalho;

detecte leakage;

aproveite nosso código existente;

distribua as tarefas entre nós;

diga explicitamente quando devemos parar de explorar uma ideia.

Quando houver várias opções, explique o trade-off e indique qual devemos executar primeiro, sem tratar o resultado como garantido.

22. Ordem da sua resposta

Siga exatamente esta ordem:

Resumo do desafio em linguagem simples

Diagnóstico do Notebook 1

Diagnóstico do Notebook 2

Problemas críticos encontrados

O que manter

O que descartar

Estratégia de validação

Baselines

Experimentos prioritários

Divisão de tarefas entre nós

Cronograma das próximas 24 horas

Código necessário

Checklist de submissão

Plano B caso o modelo principal não funcione

Só depois de analisar os notebooks proponha mudanças estruturais.

Nosso objetivo é transformar o trabalho que já temos em uma solução competitiva dentro das próximas 24 horas.
