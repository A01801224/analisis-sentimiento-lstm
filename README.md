# Análisis de sentimiento en tweets de aerolíneas con LSTM

**Autor:** Emilio Páez de la Mora — A01801224
**Módulo 5:** Implementación de un modelo de deep learning

Modelo de deep learning (Keras + TensorFlow) que clasifica el sentimiento de tweets dirigidos
a aerolíneas de EE. UU. como **negativo, neutral o positivo**, usando una red recurrente LSTM
con embeddings preentrenados GloVe.

## Estructura del repositorio
| Carpeta | Descripción |
|---|---|
| **`Segunda Entrega/`** | **Versión final (la que se evalúa).** Incorpora la retroalimentación: conservar emojis y embeddings preentrenados GloVe |
| `Primer entrega/` | Versión intermedia, la que recibió retroalimentación |

Cada carpeta contiene:

| Archivo | Descripción |
|---|---|
| `analisis_sentimiento_lstm*.ipynb` | Reporte completo: introducción, datos, desarrollo y ajuste del modelo, resultados, conclusiones y aplicación |
| `modelo_final.keras` | Modelo final entrenado (arquitectura + pesos) |
| `vocabulario.txt` | Vocabulario de 5,000 palabras usado para convertir el texto a números (necesario para la aplicación) |

## Cambios respecto a la entrega intermedia
- **Iteración 4 — Conservar emojis:** los emojis se convierten a palabras (❤️ → `emoji_red_heart`)
  en lugar de eliminarlos. No mejoró el modelo: solo el 3.4% de los tweets tiene emojis.
- **Iteración 5 — GloVe congelado:** la capa de Embedding parte de vectores preentrenados con
  2 mil millones de tweets (GloVe Twitter, 100 dimensiones). Casi eliminó el overfitting.
- **Iteración 6 — GloVe con fine-tuning:** los vectores de GloVe se ajustan durante el
  entrenamiento. Es el **modelo final**.

## Datos
**Twitter US Airline Sentiment** (14,640 tweets, febrero 2015), originalmente de CrowdFlower.
Fuente: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

Ni el dataset ni GloVe se incluyen en el repositorio: el notebook descarga ambos
automáticamente (el dataset con `kagglehub` y GloVe desde Hugging Face, ~1.4 GB).

## Modelo final (V6)
`Embedding(5000, 100)` inicializado con GloVe Twitter y ajustable → `Dropout(0.3)` →
`LSTM(64)` → `Dropout(0.5)` → `Dense(3, softmax)`, entrenado con EarlyStopping.

| Versión | Cambio | F1 macro (validación) |
|---|---|---|
| Base | Sin regularización | 0.680 |
| V1 | Embedding 32 + Dropout + EarlyStopping | 0.740 |
| V2 | V1 + pesos por clase + bidireccional | 0.703 |
| V3 | V1 + bidireccional | 0.741 |
| V4 | V1 + emojis | 0.737 |
| V5 | V1 + GloVe congelado | 0.749 |
| **V6 (final)** | **V1 + GloVe con fine-tuning** | **0.765** |

**Resultado en el conjunto de prueba:**

| Modelo | Accuracy | F1 macro |
|---|---|---|
| V1 (entrega intermedia) | 78.6% | 0.727 |
| **V6 (entrega final)** | **79.5%** | **0.729** |

Línea base (predecir siempre *negative*): 62.9%. La mejora en prueba es menor que en
validación; el análisis está en la sección 5.1 del notebook.

## Cómo usarlo
1. Abrir `Segunda Entrega/analisis_sentimiento_lstm_final.ipynb` en Google Colab
   (con GPU: *Entorno de ejecución → Cambiar tipo → T4 GPU*).
2. Ejecutar las celdas en orden. La sección **7. Aplicación** contiene la función
   `predecir_sentimiento(texto)`, que recibe un tweet y regresa su sentimiento:

```python
predecir_sentimiento("@united my flight was delayed 4 hours and nobody told us anything")
# Sentimiento: NEGATIVE (98.8%)
```

Para usar solo la aplicación sin reentrenar, basta con subir `modelo_final.keras` y
`vocabulario.txt` a Colab y ejecutar las celdas de importación, `limpiar_texto` y la Sección 7.
El archivo de GloVe no es necesario: sus vectores ya están guardados dentro del modelo.

## Tecnologías
Python · TensorFlow / Keras · pandas · scikit-learn · matplotlib · seaborn · emoji · GloVe