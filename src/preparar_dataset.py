"""Prepara el dataset postal y asigna la etiqueta regional desde la provincia."""

from __future__ import annotations

from pathlib import Path
import unicodedata

import pandas as pd


# ============================================================
# 1. RUTAS DE ENTRADA Y SALIDA
# ============================================================
#
# Las rutas parten de la carpeta del proyecto. Así el programa
# puede ejecutarse desde otro directorio sin cambiar los paths.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "geonames_ec_base.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "dataset_postal_etiquetado.csv"


# ============================================================
# 2. NORMALIZAR NOMBRES DE PROVINCIA
# ============================================================
#
# Se eliminan acentos y diferencias de mayúsculas para que
# "Sucumbíos" y "SUCUMBIOS" puedan compararse correctamente.

def normalize_province(value: object) -> str:
    """Quita acentos y diferencias de mayúsculas para comparar provincias."""
    text = "" if pd.isna(value) else str(value)
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return without_accents.strip().upper()


# ============================================================
# 3. DEFINIR LA AGRUPACIÓN PROVINCIAL
# ============================================================
#
# La división Norte/Sur sigue la agrupación acordada para el proyecto.

NORTH_PROVINCES = {
    normalize_province(name)
    for name in [
        "Esmeraldas", "Imbabura", "Carchi", "Sucumbíos", "Pichincha",
        "Napo", "Orellana", "Cotopaxi", "Tungurahua",
        "Santo Domingo de los Tsáchilas", "Los Ríos", "Manabí",
    ]
}
SOUTH_PROVINCES = {
    normalize_province(name)
    for name in [
        "Azuay", "Bolívar", "Cañar", "Chimborazo", "El Oro", "Guayas",
        "Loja", "Morona Santiago", "Pastaza", "Santa Elena",
        "Zamora Chinchipe",
    ]
}
GALAPAGOS = normalize_province("Galápagos")


# ============================================================
# 4. ASIGNAR LA ETIQUETA REGIONAL
# ============================================================

def assign_region(province: object) -> str | None:
    """Devuelve Norte, Sur o Insular; provincia vacía queda excluida."""
    normalized = normalize_province(province)
    if not normalized:
        return None
    if normalized in NORTH_PROVINCES:
        return "Norte"
    if normalized in SOUTH_PROVINCES:
        return "Sur"
    if normalized == GALAPAGOS:
        return "Insular"
    raise ValueError(f"Provincia sin regla de región: {province!r}")


# ============================================================
# 5. CARGAR, VALIDAR Y EXPORTAR EL DATASET
# ============================================================

def main() -> None:
    # Se comprueba la entrada antes de leerla para dar un error accionable.
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"No se encontró el archivo base: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE, dtype={"postal_code": "string"})
    if "admin_name1" not in data.columns:
        raise ValueError("El archivo debe incluir la columna admin_name1 (provincia).")

    # La etiqueta se recalcula desde la provincia. No se confía en una
    # columna region que ya pudiera existir en el archivo base.
    data["region"] = data["admin_name1"].map(assign_region)
    missing_province = int(data["region"].isna().sum())
    data = data.dropna(subset=["region"]).copy()

    # El código postal se conserva como texto para no perder ceros iniciales
    # ni introducir una interpretación numérica que no corresponde.
    data["postal_code"] = data["postal_code"].astype("string").str.zfill(6)
    invalid_codes = ~data["postal_code"].str.fullmatch(r"\d{6}")
    if invalid_codes.any():
        examples = data.loc[invalid_codes, "postal_code"].head(5).tolist()
        raise ValueError(f"Hay códigos postales inválidos. Ejemplos: {examples}")

    # Se guarda la tabla preparada y se informa el tamaño de cada clase.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Dataset creado: {OUTPUT_FILE}")
    print("Filas por región:")
    print(data["region"].value_counts().sort_index().to_string())
    print(f"Filas excluidas por provincia vacía: {missing_province}")


if __name__ == "__main__":
    main()
