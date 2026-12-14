# Aprendizaje Profundo — Trabajos prácticos

Trabajos prácticos de **Aprendizaje Profundo** de la Carrera de Especialización en Inteligencia Artificial (CEIA, FIUBA), Cohorte 26, 2026. Todos los modelos están implementados con **PyTorch** (el TP1, además, con optimizadores programados desde cero en NumPy).

## Resumen de los trabajos

| TP | Tema | Qué demuestra | Resultado principal | Modalidad |
|----|------|---------------|---------------------|-----------|
| [TP 1](TP%201) | Optimizadores (GD vs Adam) y MLP de regresión | Optimización desde cero, EDA, feature engineering sin fuga de datos, MLP en PyTorch | Adam (mini-batch) converge más rápido; MLP con R² = 0,695 | Individual |
| [TP 2](TP%202) | Clasificación binaria con embeddings (Adult Census Income) | Variables categóricas de alta cardinalidad: embeddings vs one-hot | Embeddings: accuracy 0,89 con 57 % menos parámetros | Grupo de 3 |
| [TP 3](TP%203) | Clasificador de emociones faciales con una CNN | CNN propia (sin modelos preentrenados), desbalance de clases, prueba con imágenes reales | Accuracy 82,3 % y F1 macro 0,744 en validación | Grupo de 3 |

---

## TP 1 — Optimizadores y MLP

**Parte 1: Gradiente Descendente vs Adam.** Se minimizó una función de costo no convexa (una neurona con activación `tanh` y MSE) con tres optimizadores implementados desde cero: Gradiente Descendente, Adam full-batch y Adam mini-batch, con tres learning rates (0,1, 0,01 y 0,001) y 100 épocas.

- Con lr = 0,1 los tres optimizadores llegan a un costo similar, pero a distinta velocidad: Adam mini-batch (~20 épocas) < Adam full-batch (~50) < GD (~75).
- Con lr = 0,001 ninguno converge en 100 épocas.
- Incluye la visualización 3D de las trayectorias sobre la superficie de costo y el ajuste de cada modelo sobre los datos sintéticos.

**Parte 2: MLP de regresión sobre un dataset de compras.** EDA, tratamiento de nulos, codificación de variables, ingeniería de variables por cliente (cuidando el *data leakage*) y un perceptrón multicapa en PyTorch (mínimo 3 capas ocultas de 32 neuronas, ReLU, Adam mini-batch).

- Se probaron 7 configuraciones (arquitectura, activación, learning rate, batch size y épocas).
- Mejor resultado: **RMSE = 1842,77 y R² = 0,6954**. No se alcanzó el objetivo de R² > 0,70: la conclusión del trabajo es que el límite está en la información del dataset (columnas de categorías de producto de alta cardinalidad y poco informativas) y no en la arquitectura.

**Tecnologías:** Python · NumPy · PyTorch · pandas · scikit-learn · Matplotlib

**Mi aporte:** trabajo individual (el compañero original dejó la materia). Fui responsable de todo el TP.

---

## TP 2 — Adult Census Income: embeddings vs one-hot

**Problema:** clasificación binaria (ingreso mayor o menor a 50K) a partir de datos censales.

**Enfoque:** EDA con análisis de cardinalidad de cada variable categórica, y comparación de dos modelos entrenados en las mismas condiciones:

- **Modelo con embeddings** para variables de alta cardinalidad (≥ 10 valores, como `skill-profile` y `native-country`).
- **Modelo con one-hot encoding** para todas las categóricas.

| | Embeddings | One-hot |
|---|---|---|
| Dimensión de entrada | 38 | 159 |
| Parámetros | 5.201 | 12.353 |
| Accuracy (validación) | 0,89 | 0,88 |
| F1 macro (validación) | 0,85 | 0,83 |

**Conclusión:** los embeddings logran un rendimiento levemente superior con una red más de 57 % más chica, y mejoran la clase minoritaria (>50K, recall 0,71 vs 0,64).

**Tecnologías:** Python · PyTorch · pandas · scikit-learn · Matplotlib / Seaborn

**Mi aporte:** la evaluación de los modelos y las conclusiones del trabajo: los gráficos de métricas y de las curvas de entrenamiento (loss, accuracy y F1), el análisis de esas curvas y la redacción de las conclusiones finales de la comparación entre embeddings y one-hot. El resto del trabajo se realizó en grupo.

---

## TP 3 — Clasificador de emociones faciales (CNN)

**Problema:** clasificar una imagen de un rostro en una de 7 emociones (alegría, tristeza, enojo, miedo, sorpresa, disgusto y seriedad) con una CNN construida desde cero, **sin modelos preentrenados**.

**Datos:** 15.339 imágenes de 100×100 px (12.271 de entrenamiento y 3.068 de validación), con fuerte desbalance (4.772 imágenes de alegría contra 281 de miedo en entrenamiento).

**Enfoque:**

- **Preprocesamiento:** escala de grises, normalización con media y desvío calculados solo sobre train, y data augmentation (giro horizontal, rotación, traslación/escala y ajuste de brillo).
- **Arquitectura:** 4 bloques convolucionales (32 → 64 → 128 → 256 canales) con doble convolución 3×3, BatchNorm y ReLU, `AdaptiveAvgPool` y un clasificador denso con Dropout. 1.438.311 parámetros entrenables.
- **Entrenamiento:** AdamW (lr = 1e-3), `CrossEntropyLoss` con pesos por clase suavizados con raíz cuadrada y *label smoothing* (0,05), scheduler coseno y early stopping.

**Iteraciones:** las primeras versiones (imágenes de 48×48 y 64×64, sin BatchNorm y con ponderación de clases inversa) alcanzaban ~0,69 de accuracy, pero fallaban con fotos reales y daban una precisión de 0,22 en la clase *miedo*. La versión final (100×100 nativo, bloques con BatchNorm y ponderación suavizada) mejoró la precisión de *miedo* a 0,58.

**Resultados en validación (versión final):**

| Métrica | Valor |
|---|---|
| Accuracy | 0,8227 |
| F1 macro | 0,7442 |
| Mejor clase (alegría) | F1 0,92 |
| Clase más difícil (disgusto) | F1 0,48 (se confunde con enojo) |

**Prueba con imágenes propias:** 20 fotos sueltas, primero sin recorte y después recortando el rostro con un detector Haar Cascade de OpenCV. El recorte facial mejora los scores y reduce errores por fondo, ropa y encuadre.

**Tecnologías:** Python · PyTorch · torchvision · OpenCV · scikit-learn · Matplotlib / Seaborn

**Mi aporte:** desarrollé la parte principal del trabajo: el análisis y preprocesamiento de datos, el balanceo de clases, el diseño y entrenamiento de la CNN, la iteración entre versiones y la evaluación del modelo (métricas, matrices de confusión y análisis de resultados). La prueba con imágenes propias (puntos 4 y 5, incluido el recorte facial con Haar Cascade) la realizaron mis compañeros.

---

## Estructura del repositorio

```
├── TP 1/    # optimizadores (GD y Adam) y MLP de regresión + dataset
├── TP 2/    # Adult Census Income: embeddings vs one-hot + datos
└── TP 3/    # clasificador de emociones: notebook, fotos propias y pesos del modelo
    ├── datos_propios/   # imágenes de prueba
    └── model-v3/        # pesos (weights.pth) e historial de entrenamiento
```

## Cómo ejecutarlo

Los notebooks están pensados para correr en **Google Colab** (el TP3 con GPU). Cada uno descarga sus datos al iniciar o usa los archivos incluidos en su carpeta. El TP3 carga los pesos guardados de `model-v3`, por lo que no hace falta reentrenar para ver los resultados.

## Autoría

Trabajos presentados por **Gonzalo Rodríguez** (CEIA, FIUBA). El TP2 y el TP3 se realizaron en grupo con Denis Zhbankov y Elián Pinzás.
