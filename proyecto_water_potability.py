#Proyecto: Preprocesamiento y clasificación - Water Potability
#Espinosa Olivera Angel Arturo
#Reyes Perez Alanis
#Problematicas del banco de datos:
#  1 -> Valores perdidos  (ph, Sulfate, Trihalomethanes)
#  2 -> Desbalance de clases 61% no potable contra 39% potable
#Uso:
#    python proyecto_water_potability.py water_potability.csv
#    python proyecto_water_potability.py --synthetic     # solo para probar el script
#
# Dependencias:
#    pip install pandas numpy scikit-learn imbalanced-learn matplotlib

"""
Falta de datos, usar:
    python proyecto_water_potability.py water_potability.csv
    python proyecto_water_potability.py --synthetic     # solo para probar el script
"""
import warnings
warnings.filterwarnings("ignore")

import sys                 #necesario para poder leer el csv de water potability
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt #funcion para graficas (el de arriba es lo mismo)

from imblearn.over_sampling import SMOTE    #para balanceo, si se quiere usar otro, cambia smote por ADASYN,RandomOver(u Under)Sampling en linea 94 cambia igual smote
from imblearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED =42               
#Será la constante, sirve para tener lo aleatorio controlado, si se quita, con cada ejecucion marcara valores diferentes (no son erroneos, solo varían)
TARGET = "Potability" # 0 ->No potable 1 -> Potable

# 0. Carga de datos (necesitas el csv de kaggle si o si para que funcione bien)
def leer_datos(argv):
    if "--synthetic" in argv:  # synthetic es eso, datos sinteticos para probar que funciona
        from sklearn.datasets import make_classification
        
        X, y = make_classification(n_samples=1500, n_features=9, n_informative=5,           #son los valores del banco de datos
                                   weights=[0.61, 0.39], flip_y=0.15, random_state=SEED)    #1500 filas, 9 columnas, 61 no potable 39 potable
        cols = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
                "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
        datos = pd.DataFrame(X, columns=cols)
        datos [TARGET] = y
        rng = np.random.default_rng(SEED)
        for c, p in [("ph", .15), ("Sulfate", .24), ("Trihalomethanes", .05)]:
            datos.loc[rng.random(len(datos)) < p, c] = np.nan 
            # para revisar que el knn imputer funcione, se revisan 3 columnas, se borra 0.15 de ph, sulfate 0.24 y Tri 0.05
        return datos

    return pd.read_csv(argv[1]) 


# 1. Diagnóstico: se ve cuantos valores son nulos y como queda su balanceo
def reporte_de_inicio (datos):

    print("Reporte del dataset original")
    print("#" * 40)
    print(f"filas: {len(datos)} | columnas: {datos.shape[1] - 1}")
    
    # revisa cuantos valores faltan a cada columna
    nulos = datos.isna().sum()
    print("\ncantidad de nulos por columna:")
    print(pd.DataFrame({"nulos": nulos, "%": (nulos / len(datos) * 100).round(2)})[nulos > 0])
    print("\nresultado de las clases:")
    print(datos[TARGET].value_counts().to_frame("n").assign(
        pct=lambda t: (t["n"] / len(datos) * 100).round(2)))
    print("\n(deberia de funcionar)\n")

def arreglo_de_valores_perdidos(datos):
    #usamos Nearest Neighbors de 5 para los datos, usaremos pocos mas o menos? 
    X = datos.drop(columns=TARGET)
    ki = KNNImputer(n_neighbors=5)
    X_reparado = pd.DataFrame(ki.fit_transform(X), columns=X.columns)
    #juntamos todas las columnas, la apuntada incluida
    salida = pd.concat([X_reparado, datos[TARGET].reset_index(drop=True)], axis=1)
    
    print("\n[Problema 1] Imputación con KNN (k=5) sobre el banco original")
    print("  Nulos que quedan:", int(salida.isna().sum().sum()))
    print("  Clases (sin cambio):", salida[TARGET].value_counts().to_dict())
    return salida


def balanceo(datos):
    #SMOTE es incompatible con nan, se tienen que quitar los sectores en blanco
    
    sin_nan = datos.dropna()
    X = sin_nan.drop(columns=TARGET)
    y = sin_nan[TARGET]

    #SMOTE ayuda a la clase minorista para igualar las clases
    Xb, yb = SMOTE(random_state=SEED).fit_resample(X, y)
    salida = pd.concat([pd.DataFrame(Xb, columns=X.columns), yb.rename(TARGET)], axis=1)
    print("\n[Problema 2] Balanceo con SMOTE sobre el banco original (instancias completas)")
    print("  antes:", y.value_counts().to_dict())
    print("  después:", salida[TARGET].value_counts().to_dict())
    return salida


# 3: modelos y su evaluación
# 
def modelos():
    return {
        "Naive Bayes": (GaussianNB(),
                        {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]}),          #es rapido, solo se ajusta smoothing
        "kNN": (KNeighborsClassifier(),
                {"clf__n_neighbors": [3, 5, 7, 11, 15],
                 "clf__weights": ["uniform", "distance"],
                 "clf__p": [1, 2]}),
        "Árbol de decisión": (DecisionTreeClassifier(random_state=SEED),
                              {"clf__max_depth": [3, 5, 8, 12, None],
                               "clf__min_samples_leaf": [1, 5, 10],
                               "clf__criterion": ["gini", "entropy"]}),             #prueba que tan profundo es antes de que se sobreajuste
        "SVM": (SVC(random_state=SEED),
                {"clf__C": [0.1, 1, 10, 100],
                 "clf__gamma": ["scale", 0.01, 0.1],
                 "clf__kernel": ["rbf"]}),
        "Red neuronal": (MLPClassifier(max_iter=1000, early_stopping=True,
                                       random_state=SEED),
                         {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)],
                          "clf__alpha": [1e-4, 1e-2],
                          "clf__learning_rate_init": [1e-3, 1e-2]}),
    }


def evaluar(datos):
    X, y = datos.drop(columns=TARGET), datos[TARGET]
    # El conjunto de prueba conserva la distribución original (sin SMOTE)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    filas, matrices = [], {}
    for nombre, (clf, grid) in modelos().items():
        pipe = Pipeline([
            ("imp", KNNImputer(n_neighbors=5)),
            ("smote", SMOTE(random_state=SEED)),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        pred = gs.predict(X_te)

        print(f"\n--- {nombre} ---")
        print("Mejores parámetros:", {k.replace("clf__", ""): v
                                      for k, v in gs.best_params_.items()})
        print(classification_report(y_te, pred, digits=3))
        matrices[nombre] = confusion_matrix(y_te, pred)
        filas.append({
            "Modelo": nombre,
            "F1 macro (CV)": gs.best_score_,
            "Accuracy": accuracy_score(y_te, pred),
            "Balanced acc.": balanced_accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="macro"),
            "Recall": recall_score(y_te, pred, average="macro"),
            "F1 macro (test)": f1_score(y_te, pred, average="macro"),
            "Mejores parámetros": str({k.replace("clf__", ""): v
                                       for k, v in gs.best_params_.items()}),
        })
    return pd.DataFrame(filas).set_index("Modelo"), matrices


def graficar(res, matrices):
    #grafica todos los modelos
    fig, ax = plt.subplots(figsize=(8, 4))
    res[["Accuracy", "Balanced acc.", "F1 macro (test)"]].plot.bar(ax=ax, rot=15)
    ax.set_ylim(0, 1)
    ax.set_title("Comparación de clasificadores")
    plt.tight_layout()
    plt.savefig("comparacion_modelos.png", dpi=150)

    fig, axs = plt.subplots(1, len(matrices), figsize=(3.2 * len(matrices), 3.2))
    for a, (n, m) in zip(axs, matrices.items()):
        a.imshow(m, cmap="Blues")
        a.set_title(n, fontsize=9)
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xlabel("Predicho"); a.set_ylabel("Real")
        for i in range(2):
            for j in range(2):
                a.text(j, i, m[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig("matrices_confusion.png", dpi=150)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    datos = leer_datos(sys.argv)

    reporte_de_inicio(datos)

    arreglo_de_valores_perdidos(datos)   # problema 1 (por separado)
    balanceo(datos)         # problema 2 (por separado)

    print("\n" + "=" * 70)
    print("Clasificacion final (imputar -> SMOTE -> escalar ->clf)")
    print("=" * 70)
    resultados, mats = evaluar(datos)

    print("\n" + "=" * 70)
    print("Resumen de resultados")
    print("=" * 70)
    print(resultados.drop(columns="Mejores parámetros").round(3).to_string())

    resultados.to_csv("resultados.csv")
    graficar(resultados, mats)

    print("\nArchivos generados: resultados.csv, comparacion_modelos.png, matrices_confusion.png")

