# Water Potability: Preprocesamiento y clasificación

Proyecto de preprocesamiento de datos y clasificación sobre el dataset **Water Potability** (Kaggle). El script atiende dos problemáticas del banco de datos y compara cinco clasificadores para predecir si una muestra de agua es potable.

**Autores**
- Espinosa Olivera Angel Arturo
- Reyes Perez Alanis

---

## Problemáticas del dataset

| # | Problemática | Detalle | Solución aplicada |
|---|--------------|---------|-------------------|
| 1 | Valores perdidos | Columnas `ph`, `Sulfate` y `Trihalomethanes` | Imputación con **KNNImputer** (k = 5) |
| 2 | Desbalance de clases | ~61 % no potable vs. ~39 % potable | Sobremuestreo con **SMOTE** |

La variable objetivo es `Potability` (`0` = no potable, `1` = potable).

---

## Requisitos

- Python 3.8 o superior
- Dependencias:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
```

- El archivo `water_potability.csv`, descargable desde Kaggle (*Water Potability*). Debe contener las 9 variables predictoras y la columna `Potability`:
  `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.

---

## Uso

Con el dataset real:

```bash
python proyecto_water_potability.py water_potability.csv
```

Con datos sintéticos (solo para comprobar que el script funciona, no requiere el CSV):

```bash
python proyecto_water_potability.py --synthetic
```

Si se ejecuta sin argumentos, el script muestra las instrucciones de uso y termina.

> **Nota:** el modo `--synthetic` genera 1500 filas con ~61 % / 39 % de clases e introduce nulos artificiales en `ph` (15 %), `Sulfate` (24 %) y `Trihalomethanes` (5 %) para probar la imputación.

---

## ¿Qué hace el script?

1. **Carga de datos** (`leer_datos`): lee el CSV o genera datos sintéticos.
2. **Diagnóstico inicial** (`reporte_de_inicio`): imprime número de filas y columnas, nulos por columna (cantidad y porcentaje) y distribución de clases.
3. **Demostración del problema 1** (`arreglo_de_valores_perdidos`): imputa los nulos con KNN (k = 5) y muestra que no quedan valores perdidos.
4. **Demostración del problema 2** (`balanceo`): elimina filas con nulos y aplica SMOTE para igualar las clases, mostrando el conteo antes y después.
5. **Clasificación final** (`evaluar`): entrena y evalúa los modelos con el pipeline completo.
6. **Resultados** (`graficar`): guarda tablas y gráficas.

> Los pasos 3 y 4 son demostrativos y se ejecutan por separado para visualizar cada problema. La evaluación final (paso 5) **no** usa esos datos ya procesados, sino que aplica ambos tratamientos dentro del pipeline.

---

## Pipeline de clasificación

```
Imputación KNN  →  SMOTE  →  StandardScaler  →  Clasificador
```

- Se usa `Pipeline` de `imbalanced-learn`, por lo que imputación, SMOTE y escalado se ajustan **solo con los datos de entrenamiento de cada fold**. Esto evita fuga de información (*data leakage*) hacia validación y prueba.
- **División:** 75 % entrenamiento / 25 % prueba, estratificada.
- El conjunto de prueba **conserva la distribución original** (sin SMOTE), para que las métricas reflejen el escenario real.
- **Búsqueda de hiperparámetros:** `GridSearchCV` con `StratifiedKFold` de 5 particiones y métrica `f1_macro`.
- **Semilla:** `SEED = 42` para reproducibilidad. Si se quita, los resultados variarán entre ejecuciones.

### Modelos e hiperparámetros explorados

| Modelo | Hiperparámetros |
|--------|-----------------|
| Naive Bayes (`GaussianNB`) | `var_smoothing`: 1e-9, 1e-8, 1e-7, 1e-6 |
| kNN | `n_neighbors`: 3, 5, 7, 11, 15 · `weights`: uniform, distance · `p`: 1, 2 |
| Árbol de decisión | `max_depth`: 3, 5, 8, 12, None · `min_samples_leaf`: 1, 5, 10 · `criterion`: gini, entropy |
| SVM | `C`: 0.1, 1, 10, 100 · `gamma`: scale, 0.01, 0.1 · `kernel`: rbf |
| Red neuronal (`MLPClassifier`) | `hidden_layer_sizes`: (16,), (32,), (32, 16) · `alpha`: 1e-4, 1e-2 · `learning_rate_init`: 1e-3, 1e-2 |

---

## Salidas

Al terminar, el script imprime en consola el reporte de clasificación de cada modelo y una tabla resumen, y genera:

| Archivo | Contenido |
|---------|-----------|
| `resultados.csv` | Métricas de todos los modelos y sus mejores parámetros |
| `comparacion_modelos.png` | Gráfica de barras: Accuracy, Balanced accuracy y F1 macro (test) |
| `matrices_confusion.png` | Matriz de confusión de cada modelo |

**Métricas reportadas:** F1 macro (CV), Accuracy, Balanced accuracy, Precision (macro), Recall (macro) y F1 macro (test).

---

## Personalización

- **Otra técnica de balanceo:** reemplazar `SMOTE` por `ADASYN`, `RandomOverSampler` o `RandomUnderSampler` (de `imblearn`) en el import, en la función `balanceo` y en el `Pipeline` de `evaluar`.
- **Otro número de vecinos en la imputación:** cambiar `n_neighbors` en `KNNImputer`, tanto en `arreglo_de_valores_perdidos` como en el `Pipeline`.
- **Otros modelos o rejillas:** editar el diccionario devuelto por `modelos()`. Los nombres de los parámetros deben llevar el prefijo `clf__`.
- **Otra métrica de selección:** cambiar `scoring="f1_macro"` en `GridSearchCV`.

---

## Estructura

```
.
├── proyecto_water_potability.py
├── water_potability.csv          # descargar de Kaggle
├── resultados.csv                # generado
├── comparacion_modelos.png       # generado
└── matrices_confusion.png        # generado
```
