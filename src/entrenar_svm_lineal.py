"""Entrena, evalúa y guarda el clasificador SVM lineal del proyecto."""

from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC


# ============================================================
# 1. RUTAS Y PARÁMETROS DEL PROYECTO
# ============================================================
#
# Los datos, modelo y resultados quedan dentro de la carpeta
# del proyecto; la semilla hace reproducible la partición.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "dataset_postal_etiquetado.csv"
OUTPUT_DIR = PROJECT_ROOT / "resultados"
MODEL_FILE = OUTPUT_DIR / "svm_lineal_postal.joblib"
METRICS_FILE = OUTPUT_DIR / "metricas_svm.csv"
CONFUSION_FILE = OUTPUT_DIR / "matriz_confusion_svm.csv"
METADATA_FILE = OUTPUT_DIR / "modelo_svm.json"
SUMMARY_FILE = OUTPUT_DIR / "resumen_svm.txt"
GRID_RESULTS_FILE = OUTPUT_DIR / "grid_search_svm.csv"
RANDOM_SEED = 42
FEATURE_COLUMNS = [f"d{i}" for i in range(1, 7)]
CLASS_ORDER = ["Sur", "Norte"]


# ============================================================
# 2. TIPO DE VARIABLES
# ============================================================
#
# Las seis características son categóricas: cada una representa
# una posición del código postal. El proyecto no contiene variables
# numéricas continuas ni indicadores binarios que requieran otros pasos.


# ============================================================
# 3. CARGAR Y PREPARAR VARIABLES
# ============================================================

def load_binary_data() -> tuple[pd.DataFrame, pd.Series]:
    """Carga solo Norte/Sur y convierte cada código en seis dígitos texto."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"No está el dataset preparado: {DATA_FILE}. "
            "Ejecuta primero src/preparar_dataset.py."
        )

    data = pd.read_csv(DATA_FILE, dtype={"postal_code": "string"})
    data = data[data["region"].isin(["Norte", "Sur"])].copy()
    codes = data["postal_code"].astype("string").str.zfill(6)
    if not codes.str.fullmatch(r"\d{6}").all():
        raise ValueError("Cada código postal debe contener exactamente seis dígitos.")

    # Cada dígito queda como categoría; así el modelo no trata el código como
    # una magnitud numérica donde, por ejemplo, 8 fuese mayor que 2.
    features = pd.DataFrame(
        {column: codes.str[position] for position, column in enumerate(FEATURE_COLUMNS)}
    ).reset_index(drop=True)
    target = data["region"].reset_index(drop=True)
    return features, target


# ============================================================
# 4. CODIFICACIÓN Y MODELO SVM
# ============================================================
#
# Los dígitos son categorías, no medidas numéricas. Por eso se
# aplica OneHotEncoder antes de entrenar el SVM lineal.

def make_svm_pipeline() -> Pipeline:
    """Construye el único clasificador: One-Hot Encoding seguido de SVM lineal."""
    # SVC produce un margen de decisión; CalibratedClassifierCV aprende una
    # conversión sigmoid para que el simulador pueda mostrar scores tipo probabilidad.
    calibrated_svm = CalibratedClassifierCV(
        estimator=SVC(kernel="linear", C=1.0, random_state=RANDOM_SEED),
        method="sigmoid",
        cv=3,
    )
    return Pipeline([
        # OneHotEncoder transforma los seis dígitos categóricos. Una categoría
        # no vista no detiene el simulador gracias a handle_unknown="ignore".
        ("onehot", OneHotEncoder(handle_unknown="ignore")),

        # El SVM lineal aprende la frontera de decisión Norte/Sur.
        ("svm_lineal", calibrated_svm),
    ])


# ============================================================
# 5. PARTICIÓN TRAIN / VALIDACIÓN / TEST
# ============================================================

def split_data(target: pd.Series):
    """Separa datos estratificados en 70% train, 15% validación y 15% prueba."""
    indices = np.arange(len(target))
    train_idx, hold_idx = train_test_split(
        indices, test_size=0.30, random_state=RANDOM_SEED, stratify=target
    )
    validation_idx, test_idx = train_test_split(
        hold_idx,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=target.iloc[hold_idx],
    )
    return train_idx, validation_idx, test_idx


# ============================================================
# 6. BÚSQUEDA DE HIPERPARÁMETROS CON GRID SEARCH
# ============================================================

def search_best_parameters(x_train: pd.DataFrame, y_train: pd.Series):
    """Busca C y class_weight con CV estratificada usando solo entrenamiento."""
    # F1 macro da el mismo peso a las clases Norte y Sur.
    parameter_grid = {
        "svm_lineal__estimator__C": [0.1, 1.0, 10.0, 100.0],
        "svm_lineal__estimator__class_weight": [None, "balanced"],
    }
    cross_validation = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    search = GridSearchCV(
        estimator=make_svm_pipeline(),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cross_validation,
        refit=True,
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(x_train, y_train)
    return search


# ============================================================
# 7. MÉTRICAS Y MATRIZ DE CONFUSIÓN
# ============================================================

def evaluate(y_true: pd.Series, y_pred: np.ndarray,
             p_north: np.ndarray) -> dict[str, float]:
    """Calcula métricas de clasificación y calidad de los scores calibrados."""
    y_north = (np.asarray(y_true) == "Norte").astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_norte": precision_score(
            y_true, y_pred, pos_label="Norte", zero_division=0
        ),
        "recall_norte": recall_score(
            y_true, y_pred, pos_label="Norte", zero_division=0
        ),
        "f1_norte": f1_score(
            y_true, y_pred, pos_label="Norte", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "roc_auc": roc_auc_score(y_north, p_north),
        "brier": brier_score_loss(y_north, p_north),
    }


def predict_north_probability(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Extrae la probabilidad calibrada asociada específicamente a Norte."""
    north_index = list(model.classes_).index("Norte")
    return model.predict_proba(features)[:, north_index]


def add_evaluation(rows: list[dict], confusion_rows: list[dict],
                   model: Pipeline, features: pd.DataFrame,
                   target: pd.Series, split_name: str) -> dict[str, float]:
    """Registra predicciones, métricas y matriz de confusión para un bloque."""
    prediction = model.predict(features)
    probability = predict_north_probability(model, features)
    scores = evaluate(target, prediction, probability)
    rows.append({"modelo": "SVM lineal", "conjunto": split_name, **scores})

    # Con el orden fijo, TN/FP/FN/TP se interpretan respecto a Sur y Norte.
    tn, fp, fn, tp = confusion_matrix(
        target, prediction, labels=CLASS_ORDER
    ).ravel()
    confusion_rows.append({
        "modelo": "SVM lineal",
        "conjunto": split_name,
        "TN_sur": tn,
        "FP_sur_como_norte": fp,
        "FN_norte_como_sur": fn,
        "TP_norte": tp,
    })
    return scores


# ============================================================
# 8. ENTRENAR, EVALUAR Y GUARDAR ARTEFACTOS
# ============================================================

def main() -> None:
    # La prueba se mantiene separada hasta la evaluación; no se usa para ajustar.
    x, y = load_binary_data()
    train_idx, validation_idx, test_idx = split_data(y)
    x_train, y_train = x.iloc[train_idx], y.iloc[train_idx]
    x_validation, y_validation = x.iloc[validation_idx], y.iloc[validation_idx]
    x_test, y_test = x.iloc[test_idx], y.iloc[test_idx]

    # Grid Search ve únicamente train; validación y test quedan fuera de la
    # selección de hiperparámetros para reducir el riesgo de fuga de información.
    search = search_best_parameters(x_train, y_train)
    model = search.best_estimator_
    metric_rows: list[dict] = []
    confusion_rows: list[dict] = []
    add_evaluation(metric_rows, confusion_rows, model,
                   x_validation, y_validation, "validacion")
    add_evaluation(metric_rows, confusion_rows, model, x_test, y_test,
                   "prueba_modelo_train")

    # Después de evaluar, se repite Grid Search usando train+validación. La
    # prueba permanece intacta y se utiliza solo para la medición final.
    x_train_validation = pd.concat([x_train, x_validation], ignore_index=True)
    y_train_validation = pd.concat([y_train, y_validation], ignore_index=True)
    final_search = search_best_parameters(x_train_validation, y_train_validation)
    final_model = final_search.best_estimator_
    final_scores = add_evaluation(
        metric_rows, confusion_rows, final_model, x_test, y_test, "prueba_final"
    )

    # Todos los artefactos del experimento quedan juntos dentro de resultados/.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_FILE)
    pd.DataFrame(metric_rows).to_csv(
        METRICS_FILE, index=False, encoding="utf-8-sig", float_format="%.6f"
    )
    pd.DataFrame(confusion_rows).to_csv(
        CONFUSION_FILE, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(final_search.cv_results_).to_csv(
        GRID_RESULTS_FILE, index=False, encoding="utf-8-sig"
    )

    metadata = {
        "modelo": "SVM lineal",
        "kernel": "linear",
        "mejores_parametros": final_search.best_params_,
        "mejor_f1_macro_cv": float(final_search.best_score_),
        "grid_search": {
            "C": [0.1, 1.0, 10.0, 100.0],
            "class_weight": [None, "balanced"],
            "validacion_cruzada": "5-fold estratificada",
            "metrica_seleccion": "F1 macro",
        },
        "codificacion": "One-Hot por posición del dígito",
        "calibracion": "sigmoid, validación cruzada de 3 particiones",
        "particion": {"entrenamiento": 0.70, "validacion": 0.15, "prueba": 0.15},
        "random_seed": RANDOM_SEED,
        "features": FEATURE_COLUMNS,
        "clases": CLASS_ORDER,
        "registros_binarios": int(len(y)),
    }
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # El reporte explica la calidad del clasificador y la limitación estructural
    # de que la etiqueta se deriva de la misma provincia que codifica el prefijo.
    summary = [
        "RESULTADOS DEL CLASIFICADOR SVM LINEAL",
        f"Registros Norte/Sur: {len(y)}; Norte={int((y == 'Norte').sum())}; Sur={int((y == 'Sur').sum())}.",
        f"Partición: train={len(train_idx)}, validación={len(validation_idx)}, prueba={len(test_idx)}.",
        "Clasificador: SVC con kernel lineal; hiperparámetros elegidos mediante GridSearchCV.",
        f"Mejores parámetros finales: {final_search.best_params_}.",
        f"F1 macro promedio en validación cruzada final: {final_search.best_score_:.4f}.",
        "Las probabilidades se calibran con sigmoid; deben interpretarse como estimaciones, no certezas.",
        "",
        "MÉTRICAS:",
        pd.DataFrame(metric_rows).to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        ),
        "",
        "PRUEBA FINAL DEL MODELO REAJUSTADO:",
        ", ".join(f"{name}={value:.4f}" for name, value in final_scores.items()),
        "",
        "LIMITACIÓN DEL PROBLEMA:",
        "La etiqueta regional se asigna por provincia y el prefijo postal representa la provincia.",
        "El modelo aprende esa relación del dataset; el resultado no prueba una ventaja frente a la regla postal directa.",
    ]
    SUMMARY_FILE.write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nModelo guardado en: {MODEL_FILE}")
    print(f"Resultados del Grid Search: {GRID_RESULTS_FILE}")


if __name__ == "__main__":
    main()
