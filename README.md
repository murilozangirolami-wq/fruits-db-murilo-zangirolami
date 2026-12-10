# Fruits DB — Processamento Digital de Imagens

**Autor da implementação de 2026:** Murilo Zangirolami  
**Programa:** Programa de Pós-Graduação em Ciência da Computação (PPGComp) — UNIOESTE / UTFPR  
**Disciplina:** Processamento Digital de Imagens — Mestrado, 2026-2

Projeto de reconhecimento de frutas desenvolvido para a disciplina de Processamento Digital de Imagens, com seis etapas experimentais.

## 1. Introdução e objetivo

Este projeto investiga técnicas de processamento digital de imagens aplicadas ao reconhecimento de frutas. O fluxo experimental compreende a organização de uma base de imagens, anotação de objetos, aumento de dados, normalização, segmentação e classificação supervisionada. O objetivo é comparar uma abordagem tradicional, baseada na extração explícita de características e em uma máquina de vetores de suporte (Support Vector Machine — SVM), com uma rede neural convolucional (Convolutional Neural Network — CNN).

## 2. Base de imagens e procedência

A base de entrada contém 400 arquivos PNG legíveis, distribuídos igualmente em dez classes, com resolução de 6016 × 4512 pixels, três canais RGB, duas vistas (V1 e V2) e dois fundos (B: preto; W: branco). A auditoria técnica relatou zero inconsistências nas imagens após excluir da validação de nomenclatura os 19 arquivos auxiliares CSV e LOG.

O projeto aproveita fotografias e anotações da base coletiva de 2023 ([fruits-db](https://github.com/lunaluiza/fruits-db/tree/main)). A implementação e os experimentos atuais constituem uma adaptação ao roteiro de 2026. A autorização para reutilização e republicação do material deve ser confirmada antes da publicação.

As variações produzidas digitalmente por espelhamento, rotação, recorte e ajustes de intensidade são identificadas nos arquivos `novas_instancias.csv` e no manifesto de procedência. Elas não representam novas capturas ou frutas físicas distintas. Os horários identificados nos registros como simulados não são datas reais de captura.

A base de entrada é composta por 200 capturas de origem e 200 imagens derivadas, correspondentes a cinco grupos físicos por classe, conforme a procedência registrada em `results/procedencia_imagens.csv` e os metadados em `metadata.csv`. O requisito de dez instâncias físicas por classe não é atendido integralmente nesse escopo.

| ID | Classe | Arquivos de entrada |
|---:|---|---:|
| 0 | apple | 40 |
| 1 | banana | 40 |
| 2 | grape | 40 |
| 3 | jabuticaba | 40 |
| 4 | lemon | 40 |
| 5 | orange | 40 |
| 6 | pear | 40 |
| 7 | strawberry | 40 |
| 8 | tangerine | 40 |
| 9 | tomato | 40 |
| | Total | 400 |

Padrão de nomenclatura: `<CLASSID>-<IMG_SEQUENCE>-V1|V2-B|W.png`. O identificador do arquivo não é necessariamente um identificador físico independente: as relações entre capturas e derivações são registradas separadamente.

## 3. Organização e reprodução do projeto

Os notebooks foram desenvolvidos para execução no Google Colab. A pasta principal no Google Drive é `MyDrive/fruits-db-murilo-zangirolami`. Os resultados de cada etapa são registrados em manifestos e relatórios CSV.

```text
fruits-db-murilo-zangirolami/
├── original/
├── augmented_dataset/
├── normalized_dataset/
├── ground_truth/
├── segmented_dataset/
├── results/
├── notebooks/
├── annotations.xml
├── metadata.csv
└── README.md
```

A pasta `original` é o nome histórico do diretório de entrada e contém capturas e derivações, distinguidas pelos registros de procedência. A pasta `ground_truth` contém 100 máscaras de origem manual e 100 máscaras derivadas geometricamente dessas referências. O arquivo `ground_truth/procedencia_mascaras.csv` distingue suas origens. As 400 máscaras automáticas ficam separadas em `segmented_dataset`.

| Notebook | Finalidade |
|---|---|
| `01_dataset_entrega.ipynb` | Auditoria, metadados, procedência e montagens |
| `02_data_annotation_entrega.ipynb` | Leitura, validação e visualização das anotações definitivas |
| `03_data_augmentation_entrega.ipynb` | Logaritmo, exponencial e filtro da média |
| `04_data_normalization_entrega.ipynb` | Equalização e estatísticas por classe |
| `05_segmentation_entrega.ipynb` | Segmentação automática, referências e retângulos |
| `06_classification_entrega.ipynb` | Comparação SVM e CNN |

Para executar os notebooks, disponibilize a estrutura de arquivos indicada no Google Drive, abra os arquivos `.ipynb` no Google Colab e execute as células na ordem dos notebooks 01 a 06. As versões de entrega dos notebooks 03, 04 e 05 utilizam `REGERAR = False` por padrão para reaproveitar as saídas existentes; altere para `True` quando for necessário regenerar os resultados. O notebook 06 utiliza `TREINAR = False` para carregar os modelos salvos, preservando a divisão de dados já realizada. A GPU é opcional para a CNN. Os arquivos definitivos de anotação, manifestos e modelos devem acompanhar a entrega.

**Download da base:** o endereço público será acrescentado após a publicação e verificação do arquivo TAR.GZ. A disponibilização pública ainda não foi confirmada.

## 4. Metodologia

### 4.1. Construção e validação da base

São verificadas a legibilidade, a resolução, o formato PNG, o modo RGB, a nomenclatura e as combinações de ângulo e fundo. As montagens permitem observar a organização das classes. O manifesto de procedência vincula imagens derivadas à captura de origem, permitindo identificar amostras correlacionadas.

### 4.2. Anotação dos objetos

As bounding boxes existentes no XML são associadas às imagens pelo nome e pela classe. As coordenadas são convertidas para a orientação de exibição quando necessário. Para uma rotação de 180°, uma caixa com limites (x1, y1, x2, y2), em uma imagem de dimensões W × H, transforma-se em (W−x2, H−y2, W−x1, H−y1). A revisão visual verifica o alinhamento dos retângulos. O arquivo `results/bounding_boxes_definitivas.csv` reúne 200 anotações anteriores recuperadas e 200 caixas obtidas por segmentação automática e inspeção visual, incluindo ajustes quando necessários. As origens permanecem distinguíveis; as caixas automáticas não são apresentadas como novas anotações independentes inteiramente manuais.

### 4.3. Aumento de dados

As imagens são orientadas e redimensionadas para 800 × 600 pixels, preservando os arquivos de entrada. Para intensidades normalizadas no intervalo [0,1], são aplicadas três transformações:

- Logaritmo: g(x) = ln(1+x)/ln(2).
- Exponencial: g(x) = (exp(2x)−1)/(exp(2)−1).
- Filtro da média: convolução com núcleo uniforme 5 × 5, de coeficientes 1/25, e tratamento de borda por reflexão.

A transformação logarítmica expande intensidades baixas; a exponencial as comprime; a média suaviza variações espaciais. Cada arquivo de entrada produz três versões processadas. Foram geradas 1.200 imagens, sendo 600 provenientes diretamente das capturas de origem e 600 provenientes de imagens previamente derivadas.

### 4.4. Normalização

A equalização global de histogramas é aplicada ao canal Y no espaço YCrCb. A transformação é determinada pela distribuição acumulada das intensidades e as imagens retornam ao espaço RGB após a equalização. São calculados o protótipo médio RGB, o histograma médio relativo de luminância e a variância populacional por intensidade entre os histogramas das imagens da classe. As formalizações estão incluídas no notebook 04.

Nos exemplos observados, a equalização ampliou o contraste, mas também evidenciou texturas dos fundos e sombras. O histograma médio da classe Tangerine apresentou picos associados, provavelmente, às condições de fundo, com distribuição mais espalhada após a equalização. O protótipo médio apresenta borramento decorrente da variação espacial dos objetos.

### 4.5. Segmentação

O método automático utiliza a representação CIELAB, a estimativa de cor do fundo a partir das bordas, a distância de cor, a limiarização de Otsu e operações morfológicas. As máscaras binárias utilizam 0 para o fundo e 1 para o objeto, e os retângulos delimitadores são calculados sobre a região segmentada.

As 100 referências de origem manual incluem 48 marcações recuperadas da base anterior e 52 novas marcações realizadas sobre capturas de origem, com ajustes posteriores em duas máscaras. Foram produzidas 100 referências adicionais por transformação geométrica das máscaras manuais, empregando interpolação pelo vizinho mais próximo para preservar os rótulos binários. Todas as referências foram organizadas em `ground_truth` com registro de procedência. As máscaras automáticas não são contabilizadas como anotações manuais. A cobertura estritamente manual é de 50% das capturas de origem e de 25% da base de entrada ampliada; com as referências derivadas, a cobertura da base ampliada chega a 50%.

### 4.6. Classificação

A SVM utiliza recortes delimitados pelas bounding boxes, redimensionados para 128 × 128 pixels. Os descritores incluem histograma de gradientes orientados (HOG), histogramas HSV e padrões binários locais (LBP). A padronização é ajustada no treinamento, e o hiperparâmetro C do núcleo RBF é escolhido pelo F1 macro de validação.

A CNN recebe as imagens RGB completas do `augmented_dataset`, redimensionadas para 128 × 128 pixels, com três blocos convolucionais e pooling, agregação global, camada densa, dropout e saída softmax. O treinamento utiliza Adam, entropia cruzada categórica esparsa e parada antecipada por perda de validação.

Os dois métodos utilizam exatamente as mesmas amostras e subconjuntos. Para o experimento de escopo reduzido, são consideradas as três transformações das capturas de origem (600 amostras). Imagens previamente derivadas por transformações geométricas ficam fora dessa comparação. Com cinco grupos físicos por classe, a divisão adotada é 60/20/20, reservando três grupos para treino, um para validação e um para teste. A proporção difere dos 80/10/10 do roteiro, mas impede que versões da mesma fruta sejam distribuídas entre subconjuntos. A semente utilizada é 42.

## 5. Resultados e discussão

### 5.1. Auditoria e processamento

| Indicador | Resultado |
|---|---:|
| Arquivos de entrada legíveis | 400 |
| Inconsistências técnicas identificadas na auditoria | 0 |
| Capturas de origem | 200 |
| Imagens previamente derivadas | 200 |
| Bounding boxes definitivas | 400 |
| Imagens aumentadas | 1.200 |
| Imagens normalizadas | 400 |
| Classes com estatísticas de normalização | 10 |
| Máscaras automáticas | 400 |
| Retângulos automáticos não vazios | 400 |
| Referências de origem manual | 100 |
| Referências geometricamente derivadas | 100 |

A variância média dos histogramas normalizados foi calculada para as dez classes. A menor foi observada em banana (0,000187) e a maior em strawberry (0,000333). Na segmentação, frutas escuras sobre fundo preto, especialmente uvas, apresentaram dificuldades de separação entre objeto e fundo. A obtenção de um retângulo não garante que o contorno esteja correto.

### 5.2. Classificação

O conjunto de classificação possui 600 amostras, com 360 de treinamento, 120 de validação e 120 de teste. Cada classe possui 12 amostras no teste. O hiperparâmetro selecionado para a SVM foi C = 10.

| Modelo | Acurácia global | Acurácia média por classe | F1 macro | AUC macro* |
|---|---:|---:|---:|---:|
| SVM | 78,33% | 78,33% | 78,59% | aproximadamente 95,13% |
| CNN | 77,50% | 77,50% | 76,46% | aproximadamente 97,65% |

*Valores de AUC macro registrados na avaliação anterior; conferir os valores exatos no arquivo `auc_por_classe.csv`. As acurácias e F1 macro foram conferidas a partir das matrizes de confusão da execução final. A acurácia global e a média por classe coincidem porque o teste é balanceado.

A SVM acertou 94 das 120 amostras e a CNN acertou 93. A SVM classificou corretamente todas as amostras de banana, grape e jabuticaba; seu principal erro foi classificar sete laranjas como limões. A CNN acertou todas as amostras de pear, strawberry e tomato, mas confundiu dez jabuticabas com uvas. A semelhança visual entre algumas frutas pode contribuir para esses erros; as matrizes, isoladamente, não demonstram a causa.

A SVM apresentou maior acurácia e F1 macro, enquanto a CNN apresentou maior AUC macro na avaliação registrada. A diferença de uma imagem corretamente classificada não estabelece superioridade geral. A AUC avalia a ordenação dos escores em diferentes limiares e não equivale à acurácia de classificação.

Resultados e gráficos: `results/classification_escopo_reduzido/`, incluindo `metricas_classificacao.csv`, `auc_por_classe.csv`, `SVM_confusao.png`, `CNN_confusao.png`, `roc_macro.png`, `roc_classes.png` e `treinamento_cnn.png`.

## 6. Limitações

- A base contém cinco instâncias físicas por classe, em vez das dez solicitadas. As 200 derivações digitais não são novas capturas independentes.
- A segmentação possui 100 máscaras de origem manual e 100 derivadas. A cobertura estritamente manual corresponde a 25% da base ampliada, abaixo dos 50% solicitados.
- A classificação utiliza 600 das 1.200 imagens aumentadas e uma divisão agrupada de 60/20/20, em vez de 80/10/10. Essa escolha preserva a separação por fruta física e evita compartilhar versões da mesma fruta entre os subconjuntos.
- As métricas por imagem incluem versões correlacionadas da mesma captura; os resultados não representam uma avaliação sobre uma nova coleta independente. A comparação envolve entradas diferentes (recortes na SVM e imagens completas na CNN), conforme o roteiro.

## 7. Considerações finais

O projeto integra as seis etapas de processamento digital de imagens para reconhecimento de frutas. Os resultados evidenciam a aplicação de transformações de intensidade, convolução, equalização de histogramas, segmentação por cor e classificação supervisionada. Os classificadores apresentaram desempenhos próximos em acurácia, com diferenças por classe. A ampliação da diversidade física da coleta e das anotações manuais independentes é necessária para atender integralmente aos requisitos e ampliar a validade da avaliação.

## 8. Referências e créditos

- Roteiro da disciplina de Processamento Digital de Imagens, PPGComp, revisão de 09/08/2026.
- Base coletiva de 2023: [fruits-db](https://github.com/lunaluiza/fruits-db/tree/main). Crédito à equipe original pela coleta e pelas anotações reaproveitadas. Confirmar as permissões de reutilização e republicação antes de disponibilizar os arquivos publicamente.
- Documentação das bibliotecas: [OpenCV](https://docs.opencv.org/), [scikit-image](https://scikit-image.org/docs/stable/), [scikit-learn](https://scikit-learn.org/stable/), [SciPy](https://docs.scipy.org/doc/scipy/) e [TensorFlow](https://www.tensorflow.org/).
