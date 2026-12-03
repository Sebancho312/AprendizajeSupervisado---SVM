"""Simula la clasificación Norte/Sur de un envío usando el SVM lineal."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import uuid

import joblib
import pandas as pd

from entrenar_svm_lineal import DATA_FILE, FEATURE_COLUMNS, MODEL_FILE


# ============================================================
# 1. PREFIJOS Y RUTAS ESPECIALES
# ============================================================
#
# Galápagos y las zonas no delimitadas se atienden fuera del
# clasificador binario. Los demás prefijos usan la región acordada.

REGION_BY_PREFIX = {
    "01": "Sur", "02": "Sur", "03": "Sur", "04": "Norte",
    "05": "Norte", "06": "Sur", "07": "Sur", "08": "Norte",
    "09": "Sur", "10": "Norte", "11": "Sur", "12": "Norte",
    "13": "Norte", "14": "Sur", "15": "Norte", "16": "Sur",
    "17": "Norte", "18": "Norte", "19": "Sur", "21": "Norte",
    "22": "Norte", "23": "Norte", "24": "Sur",
}


# ============================================================
# 2. VALIDAR Y PREPARAR LA ENTRADA
# ============================================================

def make_input(code: str) -> pd.DataFrame:
    """Valida el código y crea las seis variables que espera el pipeline."""
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError("El código postal debe tener exactamente seis dígitos.")
    return pd.DataFrame(
        [{column: code[index] for index, column in enumerate(FEATURE_COLUMNS)}],
        columns=FEATURE_COLUMNS,
    )


# ============================================================
# 3. CLASIFICAR Y GENERAR LA DECISIÓN SIMULADA
# ============================================================

def handle_code(code: str, model, known_codes: set[str]) -> None:
    """Genera una decisión simulada, alertas y acción de ruteo."""
    transaction_id = (
        "ENV-" + datetime.now().strftime("%Y%m%d-%H%M%S-")
        + uuid.uuid4().hex[:6].upper()
    )
    print(f"Transacción: {transaction_id} | Código: {code}")

    # Los códigos especiales no son parte de la clasificación binaria.
    if code.startswith("20"):
        print("Clasificación: Insular (Galápagos), fuera del SVM binario.")
        print("Acción: derivar a la ruta u operador insular.")
        return
    if code.startswith("90"):
        print("Alerta: zona postal no delimitada, excluida del entrenamiento.")
        print("Acción: verificar ubicación y asignar ruta manualmente.")
        return

    prefix = code[:2]
    if prefix not in REGION_BY_PREFIX:
        print(f"Alerta: no existe una regla regional para el prefijo {prefix}.")
        print("Acción: detener el ruteo automático y verificar el código.")
        return

    # El modelo predice etiqueta y score calibrado para la entrada individual.
    features = make_input(code)
    predicted_region = model.predict(features)[0]
    classes = list(model.classes_)
    probabilities = model.predict_proba(features)[0]
    p_north = float(probabilities[classes.index("Norte")])
    p_south = float(probabilities[classes.index("Sur")])
    print(f"Predicción del SVM lineal: {predicted_region}")
    print(f"Scores calibrados: Norte={p_north:.1%}; Sur={p_south:.1%}")

    # Estas alertas complementan la salida del modelo; no modifican su predicción.
    alerts = []
    if code not in known_codes:
        alerts.append("el código no aparece en el dataset de referencia")
    if max(p_north, p_south) < 0.70:
        alerts.append("score máximo inferior al umbral operativo de 70%")
    if predicted_region != REGION_BY_PREFIX[prefix]:
        alerts.append("la predicción discrepa de la región asignada al prefijo")
    if alerts:
        print("Alerta: " + "; ".join(alerts) + ".")

    # La acción convierte la etiqueta en una decisión de ruteo simulada.
    destination = "centro operativo Norte" if predicted_region == "Norte" else "centro operativo Sur"
    suffix = " después de verificar el código" if alerts else ""
    print(f"Acción: derivar al {destination}{suffix}.")


# ============================================================
# 4. CARGAR EL MODELO Y ATENDER ENTRADAS INTERACTIVAS
# ============================================================

def main() -> None:
    # Se verifican los artefactos antes de cargar modelo y códigos conocidos.
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "No existe el modelo. Ejecuta primero src/entrenar_svm_lineal.py."
        )
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "No existe el dataset. Ejecuta primero src/preparar_dataset.py."
        )

    model = joblib.load(MODEL_FILE)
    data = pd.read_csv(DATA_FILE, dtype={"postal_code": "string"})
    known_codes = set(
        data.loc[data["region"].isin(["Norte", "Sur"]), "postal_code"]
        .astype("string").str.zfill(6)
    )

    print("SIMULADOR POSTAL CON SVM LINEAL")
    print("Ingresa un código postal de seis dígitos o 'salir'.")
    while True:
        code = input("Código postal: ").strip()
        if code.casefold() in {"salir", "q", "quit"}:
            print("Simulación finalizada.")
            break
        if not re.fullmatch(r"\d{6}", code):
            print("Código inválido: ingresa exactamente seis dígitos.\n")
            continue
        handle_code(code, model, known_codes)
        print()


if __name__ == "__main__":
    main()
