# Análisis de desinformación en redes sociales mediante detección de rumores

## 1. Introducción

La desinformación en redes sociales se ha convertido en un problema relevante por la rapidez con la que contenidos dudosos, falsos o no verificados pueden difundirse entre usuarios. Plataformas como Twitter/X permiten que noticias, rumores y opiniones se propaguen de forma masiva en muy poco tiempo, influyendo en la percepción pública de determinados eventos.

Este proyecto aborda el problema de la detección automática de rumores en redes sociales mediante técnicas de tratamiento de datos, procesamiento del lenguaje natural y aprendizaje automático supervisado.

El objetivo principal es comparar distintas estrategias de representación textual y distintos modelos predictivos para clasificar publicaciones de Twitter/X en dos clases:

- `rumour`: publicaciones asociadas a rumores.
- `non-rumour`: publicaciones no asociadas a rumores.

Aunque el dataset utilizado no mide directamente la polarización ideológica, el análisis de rumores y contenidos no verificados está relacionado con la propagación de desinformación, fenómeno que puede contribuir a reforzar creencias previas y alimentar dinámicas de polarización informativa.

---

## 2. Dataset utilizado

El dataset utilizado es **PHEME Veracity**, un conjunto de datos formado por conversaciones reales de Twitter/X asociadas a distintos eventos de actualidad.

El dataset está organizado por eventos y contiene tanto publicaciones iniciales como reacciones asociadas. En este proyecto se han utilizado principalmente los tweets fuente de cada conversación, junto con sus etiquetas de rumor y veracidad.

### 2.1 Estructura original

La estructura original del dataset contiene carpetas por evento. Dentro de cada evento, las conversaciones están separadas en:

- `rumours`
- `non-rumours`

Cada hilo contiene información del tweet fuente, reacciones y anotaciones.

A partir de esta estructura se generó un dataset tabular procesado con una fila por tweet fuente.

El archivo principal generado fue:

```text
data/processed/pheme_source_tweets_clean.csv
```

### 2.2 Variables principales

| Variable | Descripción |
|---|---|
| `event` | Evento al que pertenece el tweet |
| `thread_id` | Identificador del hilo de conversación |
| `rumour_label` | Etiqueta principal: `rumour` o `non-rumour` |
| `veracity_label` | Veracidad del rumor: `true`, `false`, `unverified` |
| `num_reactions` | Número de reacciones asociadas al hilo |
| `tweet_id` | Identificador del tweet |
| `text` | Texto original del tweet |
| `clean_text` | Texto limpio utilizado para el modelado |
| `created_at` | Fecha de publicación |
| `retweet_count` | Número de retweets |
| `favorite_count` | Número de favoritos |
| `num_hashtags` | Número de hashtags |
| `num_urls` | Número de URLs |
| `user_followers_count` | Número de seguidores del usuario |
| `user_friends_count` | Número de cuentas seguidas por el usuario |
| `user_statuses_count` | Número de publicaciones del usuario |
| `user_verified` | Indica si el usuario está verificado |

### 2.3 Tamaño del dataset procesado

| Elemento | Valor |
|---|---:|
| Número de instancias | 6425 |
| Número de variables iniciales | 19 |

La distribución de clases fue:

| Clase | Número de instancias | Porcentaje |
|---|---:|---:|
| `non-rumour` | 4023 | 62.61 % |
| `rumour` | 2402 | 37.39 % |

Existe cierto desbalance entre clases, aunque no es extremo. Por este motivo, en varios modelos se utilizaron estrategias como `class_weight="balanced"` o funciones de pérdida ponderadas.

### 2.4 Eventos incluidos

| Evento | Número de tweets |
|---|---:|
| `charliehebdo` | 2079 |
| `sydneysiege` | 1221 |
| `ferguson` | 1143 |
| `ottawashooting` | 890 |
| `germanwings-crash` | 469 |
| `putinmissing` | 238 |
| `prince-toronto` | 233 |
| `gurlitt` | 138 |
| `ebola-essien` | 14 |

---
## 3. Estructura del proyecto

```text
proyecto-polarizacion-desinformacion/
├── data/
│   ├── raw/
│   │   ├── PHEME_veracity.tar.bz2
│   │   └── convert_veracity_annotations.py
│   └── processed/
│       ├── pheme_source_tweets.csv
│       ├── pheme_source_tweets_clean.csv
│       └── muestra_pheme_veracity.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_sklearn.ipynb
│   ├── 03_word2vec.ipynb
│   ├── 04_pytorch_nn.ipynb
│   ├── 05_transformer_finetuning.ipynb
│   ├── 06_resultados_finales.ipynb
│   └── 07_extension_polarizacion.ipynb
├── src/
│   └── data_loader.py
├── results/
│   ├── figuras/
│   ├── metricas/
│   └── tablas/
├── modelos/
├── README.md
├── requerimientos.txt
└── .gitignoregitignore
```

---

## 4. Carga y preprocesamiento de datos

La carga de datos se realizó mediante el script:

```text
src/data_loader.py
```

Este script recorre la estructura original del dataset PHEME, extrae los tweets fuente, lee sus anotaciones y genera un dataframe tabular.

Durante la carga se tuvieron en cuenta varios aspectos:

- Lectura segura de archivos JSON.
- Ignorar archivos ocultos o de sistema, como `.DS_Store` o archivos que empiezan por `._`.
- Conversión de las anotaciones originales de veracidad.
- Extracción de metadatos del tweet y del usuario.
- Cálculo del número de reacciones asociadas a cada hilo.
- Eliminación de entradas inválidas o sin texto.

El dataset final cargado correctamente contiene:

```text
Filas: 6425
Columnas: 19
```

Posteriormente se realizó una limpieza textual básica para generar la variable `clean_text`.

La limpieza incluyó:

- Conversión a minúsculas.
- Eliminación de URLs.
- Eliminación de menciones a usuarios.
- Eliminación del marcador `RT`.
- Eliminación del símbolo `#`, conservando el texto del hashtag.
- Eliminación de caracteres no alfabéticos.
- Normalización de espacios.

---

## 5. Análisis exploratorio de datos

El análisis exploratorio se desarrolló en:

```text
notebooks/01_eda.ipynb
```

### 5.1 Valores nulos

El dataset procesado no presentó valores nulos en las variables principales de texto y etiqueta. Algunas columnas solo están disponibles para los tweets clasificados como rumores, como `veracity_label`, `category` e `is_turnaround`.

Esto es coherente con la estructura del dataset, ya que la veracidad solo se anota para los rumores.

### 5.2 Distribución de clases

La clase mayoritaria es `non-rumour`, con aproximadamente un 62.61 % de las instancias. La clase `rumour` representa aproximadamente un 37.39 %.

Esta distribución muestra un desbalance moderado, que se tuvo en cuenta durante el modelado.

### 5.3 Distribución de veracidad

Para los tweets etiquetados como rumores, la distribución de veracidad fue:

| Veracidad | Número de instancias |
|---|---:|
| `true` | 1067 |
| `unverified` | 697 |
| `false` | 638 |

La suma de estas categorías coincide con el número total de tweets etiquetados como `rumour`.

### 5.4 Longitud de los textos

Se analizaron dos variables derivadas:

- `text_length`: número de caracteres del tweet.
- `word_count`: número de palabras del tweet.

Los resultados globales fueron:

| Métrica | `text_length` | `word_count` |
|---|---:|---:|
| Media | 118.05 | 16.15 |
| Desviación típica | 23.50 | 4.58 |
| Mínimo | 17 | 3 |
| Mediana | 127 | 16 |
| Máximo | 152 | 31 |

La longitud media de los textos es similar entre `rumour` y `non-rumour`, por lo que la longitud por sí sola no parece ser una característica suficientemente discriminante.

### 5.5 Palabras frecuentes

Se analizaron las palabras más frecuentes de forma global y por clase.

En la clase `rumour` aparecieron con frecuencia términos como:

- `breaking`
- `police`
- `sydney`
- `ottawa`
- `hostages`
- `shooting`
- `reports`

En la clase `non-rumour` aparecieron con frecuencia términos como:

- `charliehebdo`
- `ferguson`
- `jesuischarlie`
- `attack`
- `people`

Este análisis sugiere que existen términos asociados a eventos concretos y expresiones informativas que pueden ayudar a distinguir rumores y no rumores.

---

## 6. División de datos

Para todos los modelos se utilizó la misma división estratificada:

| Conjunto | Porcentaje aproximado | Número de instancias |
|---|---:|---:|
| Train | 64 % | 4112 |
| Validation | 16 % | 1028 |
| Test | 20 % | 1285 |

La separación se realizó de forma estratificada para conservar la proporción de clases en cada subconjunto. El conjunto de test se reservó únicamente para la evaluación final de cada modelo.

---

## 7. Modelos basados en TF-IDF

El modelado con TF-IDF se desarrolló en:

```text
notebooks/02_tfidf_sklearn.ipynb
```

### 7.1 TF-IDF baseline

Primero se construyó una representación TF-IDF inicial con:

- `max_features=5000`
- `ngram_range=(1, 2)`
- `min_df=2`
- `max_df=0.90`

Sobre esta representación se entrenaron dos modelos:

- Logistic Regression.
- Linear SVM.

Los resultados en validación fueron:

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8424 | 0.8305 | 0.8385 | 0.8338 | 0.8434 |
| Linear SVM | 0.8444 | 0.8330 | 0.8363 | 0.8346 | 0.8447 |

El mejor modelo baseline fue Linear SVM. En test obtuvo:

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|---:|
| Linear SVM + TF-IDF | 0.8428 | 0.8310 | 0.8363 | 0.8334 | 0.8434 |

### 7.2 Optimización de TF-IDF

Posteriormente se realizó una optimización más amplia, probando:

- Diferentes tamaños de vocabulario.
- N-gramas de palabras.
- N-gramas de caracteres.
- Combinación de TF-IDF de palabras y caracteres.
- Diferentes valores del parámetro `C` del clasificador Linear SVM.

La mejor configuración fue una combinación de:

- TF-IDF de palabras.
- TF-IDF de caracteres.
- Linear SVM.
- `C = 0.5`.

El mejor modelo TF-IDF optimizado obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| Optimized Linear SVM | Word + Char TF-IDF | 0.8794 | 0.8705 | 0.8726 | 0.8715 | 0.8796 |

Este fue el mejor modelo global del proyecto.

---

## 8. Modelos basados en Word2Vec

El modelado con Word2Vec se desarrolló en:

```text
notebooks/03_word2vec.ipynb
```

### 8.1 Word2Vec con promedio simple

Se entrenó un modelo Word2Vec utilizando únicamente los textos del conjunto de entrenamiento. Cada tweet se representó como el promedio de los embeddings de las palabras que lo componían.

Se probaron:

- Logistic Regression.
- Linear SVM.

Los resultados en validación fueron:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Word2Vec | 0.7685 | 0.7558 | 0.7679 | 0.7592 | 0.7712 |
| Linear SVM | Word2Vec | 0.7860 | 0.7733 | 0.7856 | 0.7770 | 0.7883 |

En test, Word2Vec + Linear SVM obtuvo:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| Linear SVM | Word2Vec | 0.7743 | 0.7615 | 0.7736 | 0.7651 | 0.7769 |

### 8.2 Word2Vec ponderado por TF-IDF

Para mejorar la representación anterior, se calculó un vector de documento como promedio ponderado de los embeddings Word2Vec utilizando pesos TF-IDF.

También se probaron diferentes configuraciones de Word2Vec:

- Dimensión del vector.
- Tamaño de ventana.
- Frecuencia mínima.
- Arquitectura CBOW o Skip-gram.
- Parámetro `C` del clasificador Linear SVM.

El mejor modelo Word2Vec optimizado obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| Optimized Linear SVM | TF-IDF weighted Word2Vec | 0.8093 | 0.7969 | 0.8096 | 0.8011 | 0.8113 |

La optimización mejoró claramente el Word2Vec simple, aunque quedó por debajo de TF-IDF.

---

## 9. Red neuronal PyTorch con embeddings contextuales

El modelado con PyTorch se desarrolló en:

```text
notebooks/04_pytorch_nn.ipynb
```

En este caso se utilizaron embeddings contextuales generados con:

```text
sentence-transformers/all-mpnet-base-v2
```

Estos embeddings se utilizaron como entrada a una red neuronal MLP implementada en PyTorch.

### 9.1 Arquitecturas probadas

Se probaron varias arquitecturas de red neuronal, modificando:

- Número de capas ocultas.
- Tamaño de las capas.
- Dropout.
- Learning rate.
- Weight decay.

La mejor arquitectura en validación fue:

| Parámetro | Valor |
|---|---|
| Capas ocultas | `[512, 128]` |
| Dropout | 0.3 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Mejor época | 23 |

El modelo inicial obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| PyTorch MLP | MPNet embeddings | 0.8708 | 0.8598 | 0.8700 | 0.8640 | 0.8717 |

### 9.2 Optimización del threshold

Posteriormente se optimizó el umbral de decisión de la clase `rumour` utilizando el conjunto de validación.

El mejor threshold fue:

```text
threshold = 0.62
```

Con este ajuste, el modelo obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| PyTorch MLP threshold optimized | MPNet embeddings | 0.8763 | 0.8667 | 0.8705 | 0.8685 | 0.8766 |

Este fue el segundo mejor modelo global del proyecto, quedándose muy cerca del TF-IDF optimizado.

### 9.3 Otras variantes probadas

También se evaluaron:

- Reentrenamiento con `train + validation`.
- Logistic Regression sobre embeddings MPNet.
- Linear SVM sobre embeddings MPNet.

Estas variantes no superaron al modelo PyTorch con threshold optimizado.

---

## 10. Fine-tuning de Transformer

El fine-tuning con Transformer se desarrolló en:

```text
notebooks/05_transformer_finetuning.ipynb
```

Se utilizó el modelo:

```text
distilbert-base-uncased
```

DistilBERT fue seleccionado por ser un modelo Transformer más ligero que BERT, adecuado para un entorno de entrenamiento en CPU.

### 10.1 DistilBERT estándar

Primero se entrenó un modelo DistilBERT para clasificación binaria con:

- `num_train_epochs = 3`
- `learning_rate = 2e-5`
- `max_length = 96`
- `batch_size = 8`

El modelo obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| DistilBERT fine-tuning | distilbert-base-uncased | 0.8615 | 0.8517 | 0.8529 | 0.8523 | 0.8616 |

### 10.2 Optimización del threshold

También se probó la optimización del umbral de decisión para la clase `rumour`.

Aunque en validación parecía mejorar, en test no superó al modelo estándar:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| DistilBERT threshold optimized | distilbert-base-uncased | 0.8615 | 0.8561 | 0.8449 | 0.8498 | 0.8604 |

### 10.3 DistilBERT con weighted loss

Finalmente se entrenó una variante con función de pérdida ponderada por clase, para tener en cuenta el desbalance entre `rumour` y `non-rumour`.

Esta fue la mejor variante de DistilBERT:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| DistilBERT weighted loss | distilbert-base-uncased | 0.8630 | 0.8535 | 0.8541 | 0.8538 | 0.8631 |

Aunque mejoró ligeramente el fine-tuning estándar, no superó a TF-IDF ni a PyTorch + MPNet.

---

## 11. Comparación final de modelos

La comparación final se realizó en:

```text
notebooks/06_resultados_finales.ipynb
```

La tabla final de resultados en test fue:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF + Linear SVM | Word + Char TF-IDF | 0.8794 | 0.8705 | 0.8726 | 0.8715 | 0.8796 |
| PyTorch + MPNet | sentence-transformers/all-mpnet-base-v2 | 0.8763 | 0.8667 | 0.8705 | 0.8685 | 0.8766 |
| DistilBERT weighted | distilbert-base-uncased | 0.8630 | 0.8535 | 0.8541 | 0.8538 | 0.8631 |
| DistilBERT | distilbert-base-uncased | 0.8615 | 0.8517 | 0.8529 | 0.8523 | 0.8616 |
| DistilBERT threshold | distilbert-base-uncased | 0.8615 | 0.8561 | 0.8449 | 0.8498 | 0.8604 |
| Word2Vec + SVM | TF-IDF weighted Word2Vec | 0.8093 | 0.7969 | 0.8096 | 0.8011 | 0.8113 |

### 11.1 Mejor modelo global

El mejor modelo global fue:

```text
Optimized Linear SVM + Word + Char TF-IDF
```

con:

| Métrica | Valor |
|---|---:|
| Accuracy | 0.8794 |
| F1 macro | 0.8715 |
| F1 weighted | 0.8796 |

### 11.2 Ranking final

| Posición | Modelo | F1 macro |
|---:|---|---:|
| 1 | TF-IDF optimizado + Linear SVM | 0.8715 |
| 2 | PyTorch MLP + MPNet + threshold optimizado | 0.8685 |
| 3 | DistilBERT weighted loss | 0.8538 |
| 4 | DistilBERT estándar | 0.8523 |
| 5 | DistilBERT threshold optimized | 0.8498 |
| 6 | Word2Vec optimizado | 0.8011 |

---

## 12. Discusión de resultados

Los resultados muestran que el modelo TF-IDF optimizado con Linear SVM obtiene el mejor rendimiento global. Esto puede parecer llamativo frente a modelos más avanzados, como redes neuronales o Transformers, pero es coherente con la naturaleza del dataset.

Los tweets son textos cortos, con fuerte presencia de:

- Hashtags.
- Nombres propios.
- Términos asociados a eventos concretos.
- Expresiones de alerta o noticias de última hora.
- Patrones léxicos específicos.

En este contexto, las representaciones TF-IDF con n-gramas de palabras y caracteres son especialmente eficaces, ya que conservan señales textuales muy discriminantes.

Por otro lado, Word2Vec genera representaciones densas y semánticas, pero al promediar vectores puede perder información específica relevante. La ponderación mediante TF-IDF mejora el rendimiento de Word2Vec, pero no lo suficiente como para competir con TF-IDF optimizado.

La red neuronal PyTorch con embeddings contextuales MPNet obtiene un rendimiento muy competitivo, quedándose a solo 0.003 puntos de F1 macro respecto al mejor modelo. Esto indica que los embeddings contextuales capturan información semántica relevante para distinguir rumores y no rumores.

DistilBERT también obtiene resultados competitivos, especialmente con weighted loss, pero queda por debajo de TF-IDF y PyTorch + MPNet. Una posible explicación es que el fine-tuning se realizó con un modelo ligero y un número limitado de épocas, debido a las restricciones computacionales. Además, en tweets cortos, las señales léxicas concretas pueden ser más útiles que las representaciones semánticas generales.

---

## 13. Relación con desinformación y polarización

El proyecto se centra en la detección de rumores y contenido no verificado en redes sociales. Este enfoque está relacionado con el análisis de la desinformación, ya que los rumores pueden contribuir a la difusión de información dudosa, falsa o incompleta.

Aunque el dataset PHEME no proporciona etiquetas directas de polarización ideológica, permite estudiar un fenómeno conectado: la circulación de contenidos potencialmente desinformativos en eventos de alta repercusión social o política.

Desde esta perspectiva, la detección automática de rumores puede considerarse una etapa previa o complementaria al análisis de polarización, ya que permite identificar publicaciones susceptibles de influir en la formación de opiniones, reforzar creencias previas o alimentar dinámicas de confrontación informativa.

---

## 14. Trabajo de extensión: índice de controversia y polarización conversacional

Como extensión del proyecto básico, se ha desarrollado un análisis interpretable orientado a estudiar señales lingüísticas y conversacionales asociadas a la desinformación y a posibles dinámicas de polarización informativa.

El objetivo de esta extensión no es únicamente mejorar la clasificación de rumores, sino construir una aproximación explicable que permita analizar si los contenidos rumorológicos presentan patrones diferenciados en términos de incertidumbre, urgencia, carga emocional, confrontación e interacción.

Para ello se ha creado un índice propio denominado **Controversy / Polarization Score**, construido a partir de distintas familias de variables:

- Señales de incertidumbre: términos como `unconfirmed`, `alleged`, `claim`, `reports`, `unknown`.
- Señales de urgencia informativa: términos como `breaking`, `urgent`, `alert`, `live`, `update`.
- Señales emocionales o violentas: términos como `attack`, `dead`, `killed`, `shooting`, `hostage`, `terror`.
- Señales confrontativas: términos como `fake`, `hoax`, `lie`, `propaganda`, `blame`, `hate`.
- Señales de identidad colectiva: términos asociados a grupos, instituciones o comunidades.
- Señales estructurales: presencia de preguntas, exclamaciones, hashtags y URLs.
- Señales de propagación: número de reacciones, retweets y favoritos.

Estas variables se normalizaron y combinaron de forma ponderada para obtener un índice interpretable por tweet.

### 14.1 Comparación entre rumores y no rumores

Los resultados muestran que los tweets etiquetados como `rumour` presentan valores medios superiores en varias señales lingüísticas relevantes:

| Variable | Media en `rumour` | Media en `non-rumour` | Interpretación |
|---|---:|---:|---|
| `uncertainty_rate` | 0.0155 | 0.0032 | Mayor incertidumbre en rumores |
| `urgency_rate` | 0.0285 | 0.0134 | Mayor urgencia informativa en rumores |
| `emotional_violent_rate` | 0.0508 | 0.0299 | Mayor carga emocional/violenta en rumores |
| `controversy_polarization_score` | 0.0100 | -0.0060 | Índice superior en rumores |

Además, el test de Mann-Whitney muestra diferencias estadísticamente significativas para varias de estas variables, incluyendo el índice de controversia/polarización, con un `p-value` inferior a 0.05.

Esto sugiere que los tweets rumorológicos no solo se diferencian por su contenido textual, sino también por patrones interpretables relacionados con incertidumbre, urgencia y carga emocional.

### 14.2 Modelo interpretable con variables de controversia

Se entrenó un modelo adicional de Logistic Regression utilizando únicamente las variables diseñadas en la extensión. Este modelo no pretende superar a los modelos textuales avanzados, sino evaluar si las señales interpretables tienen capacidad predictiva.

El modelo obtuvo en test:

| Modelo | Representación | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|---:|---:|
| Interpretable Logistic Regression | Polarization and controversy features | 0.7051 | 0.6924 | 0.7024 | 0.6942 | 0.7088 |

El resultado muestra que las variables de controversia y polarización tienen capacidad predictiva moderada para distinguir rumores y no rumores. Aunque el rendimiento es inferior al de los modelos textuales completos, el modelo aporta interpretabilidad y permite identificar qué tipos de señales están asociadas a la rumorología.

### 14.3 Clustering de perfiles conversacionales

Como parte de la extensión, también se aplicó clustering sobre las variables lingüísticas y conversacionales para identificar perfiles de conversación diferenciados.

El análisis encontró tres perfiles principales:

| Cluster | Número de tweets | Tasa de rumores | Índice medio de polarización | Interpretación |
|---|---:|---:|---:|---|
| 0 | 3966 | 0.2403 | -0.0140 | Perfil mayoritario, baja tasa de rumor |
| 1 | 1678 | 0.5691 | 0.2765 | Perfil más controvertido, urgente y emocional |
| 2 | 781 | 0.6325 | -0.5230 | Perfil con alta tasa de rumor pero menor interacción/señales del índice |

Este resultado es especialmente relevante porque muestra que los tweets pueden agruparse en perfiles conversacionales con tasas de rumor muy diferentes. El cluster 1 destaca por presentar un índice medio de controversia/polarización más elevado, mayor incertidumbre, mayor urgencia y mayor carga emocional. El cluster 2, aunque presenta una tasa de rumores alta, parece representar un tipo de rumor menos asociado a interacción o carga emocional elevada.

### 14.4 Conclusión de la extensión

La extensión complementa el proyecto básico al pasar de una clasificación supervisada de rumores a un análisis interpretable de las señales lingüísticas y conversacionales asociadas a la desinformación.

Los principales resultados son:

1. Los tweets rumorológicos presentan mayor incertidumbre, urgencia informativa y carga emocional que los no rumorológicos.
2. El índice de controversia/polarización construido es significativamente mayor en rumores que en no rumores.
3. Las variables diseñadas permiten entrenar un modelo interpretable con capacidad predictiva moderada.
4. El clustering identifica perfiles conversacionales con tasas de rumor claramente diferenciadas.
5. La extensión refuerza la relación entre desinformación y patrones conversacionales potencialmente asociados a polarización informativa.

Por tanto, esta parte amplía el proyecto básico con una aproximación original, interpretable y conectada directamente con la hipótesis de partida sobre desinformación y polarización.

## 15. Conclusiones

Las principales conclusiones del proyecto son:

1. El mejor modelo global fue Linear SVM con representación TF-IDF optimizada combinando n-gramas de palabras y caracteres, con un F1 macro de `0.8715`.

2. La representación TF-IDF resultó especialmente eficaz para tweets cortos, donde palabras concretas, hashtags, nombres de eventos y patrones de caracteres tienen gran importancia discriminante.

3. Word2Vec con promedio simple obtuvo el rendimiento más bajo, aunque la ponderación mediante TF-IDF permitió mejorar considerablemente sus resultados.

4. La red neuronal PyTorch basada en embeddings contextuales MPNet obtuvo un rendimiento muy alto y cercano al mejor modelo global, con un F1 macro de `0.8685`.

5. El fine-tuning de DistilBERT produjo resultados competitivos, especialmente al incorporar weighted loss, pero no superó a TF-IDF ni a PyTorch + MPNet.

6. La extensión desarrollada permitió construir un índice interpretable de controversia/polarización conversacional. Este índice mostró valores medios superiores en tweets `rumour` que en tweets `non-rumour`.

7. Los tweets rumorológicos presentaron mayor incertidumbre, mayor urgencia informativa y mayor carga emocional/violenta que los no rumorológicos.

8. El modelo interpretable basado únicamente en variables de controversia y polarización alcanzó un F1 macro de `0.6942`, demostrando que las señales diseñadas tienen capacidad predictiva moderada.

9. El clustering de perfiles conversacionales identificó grupos con tasas de rumor claramente diferenciadas, desde un perfil mayoritario con baja tasa de rumor hasta perfiles con proporciones superiores al 50 %.

10. En conjunto, el proyecto demuestra la utilidad de combinar modelos predictivos avanzados con análisis interpretables para estudiar la relación entre desinformación, rumores y posibles dinámicas de polarización informativa.
---

## 16. Limitaciones

El proyecto presenta algunas limitaciones:

- El dataset no contiene etiquetas explícitas de polarización ideológica.
- El análisis se centra principalmente en tweets fuente, no en toda la estructura conversacional completa.
- La clasificación principal es binaria: `rumour` frente a `non-rumour`.
- El fine-tuning de Transformer se realizó con DistilBERT, un modelo ligero, debido a restricciones computacionales.
- No se explotaron en profundidad las relaciones entre usuarios ni la estructura de propagación de los hilos.
- No se realizó un análisis completo de stance detection o análisis de sentimiento.

---

## 17. Posibles líneas futuras

Como trabajo futuro se podrían explorar las siguientes mejoras:

- Clasificación multiclase de veracidad: `true`, `false`, `unverified`.
- Análisis de sentimiento asociado a rumores y no rumores.
- Stance detection sobre las respuestas de los usuarios.
- Modelado de la estructura conversacional de los hilos.
- Análisis temporal de propagación de rumores.
- Uso de modelos Transformer más potentes, como RoBERTa o BERTweet.
- Análisis temático mediante clustering o topic modeling.
- Construcción de indicadores lingüísticos de polarización.
- Incorporación de metadatos de usuario y métricas de interacción al modelado.

---

## 18. Cómo reproducir el proyecto

### 18.1 Crear entorno virtual

En Windows:

```powershell
python -m venv .venv
```

Activar el entorno:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.venv\Scripts\activate
```

### 18.2 Instalar dependencias

```powershell
python -m pip install --upgrade pip
python -m pip install -r requerimientos.txt
```

### 18.3 Ejecutar notebooks

Los notebooks deben ejecutarse en el siguiente orden:

```text
01_eda.ipynb
02_tfidf_sklearn.ipynb
03_word2vec.ipynb
04_pytorch_nn.ipynb
05_transformer_finetuning.ipynb
06_resultados_finales.ipynb
07_extension_polarizacion.ipynb
```

### 18.4 Archivos de salida

Las métricas se guardan en:

```text
results/metricas/
```

Las tablas se guardan en:

```text
results/tablas/
```

Las figuras se guardan en:

```text
results/figuras/
```

Los modelos y embeddings se guardan en:

```text
modelos/
```

---

