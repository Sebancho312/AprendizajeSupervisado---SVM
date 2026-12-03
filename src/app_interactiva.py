"""Aplicación de escritorio Tkinter para simular ruteo postal con SVM."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import uuid
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

from entrenar_svm_lineal import FEATURE_COLUMNS


# ============================================================
# 1. RUTAS Y REGLAS PROVINCIALES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "dataset_postal_etiquetado.csv"
MODEL_FILE = PROJECT_ROOT / "resultados" / "svm_lineal_postal.joblib"

# Paleta visual para mantener colores coherentes en toda la ventana.
COLOR_BG = "#eef3f8"
COLOR_NAVY = "#17324d"
COLOR_BLUE = "#2463a6"
COLOR_TEXT = "#243447"
COLOR_MUTED = "#65758b"
COLOR_CARD = "#ffffff"
COLOR_LINE = "#d9e2ec"

# La asignación por prefijo sirve como referencia para detectar desacuerdos.
# La predicción principal se obtiene del modelo SVM lineal.
REGION_BY_PREFIX = {
    "01": "Sur", "02": "Sur", "03": "Sur", "04": "Norte",
    "05": "Norte", "06": "Sur", "07": "Sur", "08": "Norte",
    "09": "Sur", "10": "Norte", "11": "Sur", "12": "Norte",
    "13": "Norte", "14": "Sur", "15": "Norte", "16": "Sur",
    "17": "Norte", "18": "Norte", "19": "Sur", "21": "Norte",
    "22": "Norte", "23": "Norte", "24": "Sur",
}


# ============================================================
# 2. CARGAR MODELO, CÓDIGOS Y FORMATO DE ENTRADA
# ============================================================

def load_known_codes() -> set[str]:
    """Carga los códigos Norte/Sur para alertar si una entrada es desconocida."""
    if not DATA_FILE.exists():
        return set()
    data = pd.read_csv(DATA_FILE, dtype={"postal_code": "string"})
    codes = data.loc[data["region"].isin(["Norte", "Sur"]), "postal_code"]
    return set(codes.astype("string").str.zfill(6))


def make_features(code: str) -> pd.DataFrame:
    """Separa el código en las seis columnas categóricas esperadas por el SVM."""
    return pd.DataFrame(
        [{column: digit for column, digit in zip(FEATURE_COLUMNS, code)}],
        columns=FEATURE_COLUMNS,
    )


# ============================================================
# 3. VENTANA PRINCIPAL Y COMPONENTES DE LA INTERFAZ
# ============================================================

class PostalSimulatorApp:
    """Ventana para simular transacciones, revisar alertas y registrar acciones."""

    def __init__(self, root: tk.Tk, model, known_codes: set[str]):
        self.root = root
        self.model = model
        self.known_codes = known_codes
        self.transactions: list[dict] = []

        self.root.title("Simulador postal | SVM lineal")
        self.root.geometry("1080x760")
        self.root.minsize(900, 650)
        self.root.configure(bg=COLOR_BG)
        self._build_interface()

    def _build_interface(self) -> None:
        """Construye encabezado, formulario, resultado e historial."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=COLOR_BG)
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT,
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=COLOR_NAVY, foreground="white",
                        font=("Segoe UI", 21, "bold"))
        style.configure("Subtitle.TLabel", background=COLOR_NAVY, foreground="#d7e7f5",
                        font=("Segoe UI", 10))
        style.configure("Section.TLabel", background=COLOR_CARD, foreground=COLOR_TEXT,
                        font=("Segoe UI", 12, "bold"))
        style.configure("Action.TButton", background=COLOR_BLUE, foreground="white",
                        font=("Segoe UI", 10, "bold"), padding=(16, 10), borderwidth=0)
        style.map("Action.TButton", background=[("active", "#174b83")])
        style.configure("Treeview", background=COLOR_CARD, foreground=COLOR_TEXT,
                        fieldbackground=COLOR_CARD, rowheight=30, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background=COLOR_NAVY, foreground="white",
                        font=("Segoe UI", 9, "bold"), padding=8)
        style.map("Treeview", background=[("selected", "#d9eaff")],
                  foreground=[("selected", COLOR_TEXT)])

        # Encabezado que identifica el propósito y el clasificador usado.
        header = tk.Frame(self.root, bg=COLOR_NAVY, padx=28, pady=22)
        header.pack(fill="x", padx=20, pady=(18, 12))
        ttk.Label(header, text="📦  Simulador postal", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header, text="Clasificación Norte / Sur  ·  SVM lineal  ·  Decisión operativa",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(5, 0))

        # Formulario: permite ingresar y enviar un código como una transacción.
        form = ttk.LabelFrame(self.root, text="  NUEVA TRANSACCIÓN  ", padding=18)
        form.pack(fill="x", padx=24, pady=9)
        form.configure(labelanchor="nw")
        ttk.Label(form, text="Código postal (6 dígitos):").grid(row=0, column=0, sticky="w")
        self.code_var = tk.StringVar()
        self.code_entry = ttk.Entry(form, textvariable=self.code_var, width=22, font=("Segoe UI", 12))
        self.code_entry.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.code_entry.bind("<Return>", lambda _event: self.process_transaction())

        ttk.Button(
            form,
            text="Simular transacción",
            command=self.process_transaction,
            style="Action.TButton",
        ).grid(row=1, column=1, padx=12, sticky="w")
        ttk.Label(
            form,
            text="Galápagos (20) usa ruta insular; zona 90 requiere revisión manual.",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))

        # Panel de decisión, acción recomendada y anomalías detectadas.
        result = ttk.LabelFrame(self.root, text="  DECISIÓN DEL MODELO  ", padding=18)
        result.pack(fill="x", padx=24, pady=9)
        self.transaction_var = tk.StringVar(value="Transacción: —")
        self.prediction_var = tk.StringVar(value="Predicción: —")
        self.action_var = tk.StringVar(value="Acción recomendada: ingresa un código postal.")
        self.alert_var = tk.StringVar(value="Alertas: ninguna")
        ttk.Label(result, textvariable=self.transaction_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(result, textvariable=self.prediction_var, style="Section.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 4)
        )

        # Resultado de clase en tipografía destacada, sin mostrar probabilidades.
        self.prediction_label = ttk.Label(
            result, textvariable=self.prediction_var,
            style="Section.TLabel", font=("Segoe UI", 22, "bold"),
        )
        self.prediction_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 8))
        result.columnconfigure(0, weight=1)
        ttk.Label(result, textvariable=self.action_var, wraplength=950).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(8, 6)
        )
        self.alert_label = ttk.Label(result, textvariable=self.alert_var, wraplength=950)
        self.alert_label.grid(row=3, column=0, columnspan=3, sticky="w")

        # Historial en memoria para que la demostración muestre transacciones sucesivas.
        history_frame = ttk.LabelFrame(self.root, text="  HISTORIAL DE ESTA SESIÓN  ", padding=12)
        history_frame.pack(fill="both", expand=True, padx=24, pady=(9, 18))
        columns = ("id", "code", "prediction", "action", "alerts")
        self.history = ttk.Treeview(history_frame, columns=columns, show="headings", height=8)
        self.history.tag_configure("Norte", background="#e8f5ee")
        self.history.tag_configure("Sur", background="#fff0ed")
        self.history.tag_configure("Especial", background="#fff7df")
        headings = {
            "id": ("Transacción", 170),
            "code": ("Código", 80),
            "prediction": ("Decisión", 110),
            "action": ("Acción", 300),
            "alerts": ("Alertas", 300),
        }
        for column, (label, width) in headings.items():
            self.history.heading(column, text=label)
            self.history.column(column, width=width, anchor="w")
        scrollbar = ttk.Scrollbar(history_frame, orient="vertical", command=self.history.yview)
        self.history.configure(yscrollcommand=scrollbar.set)
        self.history.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # ========================================================
    # 4. SIMULAR PREDICCIÓN, ALERTAS Y ACCIÓN
    # ========================================================

    def process_transaction(self) -> None:
        """Valida una entrada, clasifica, decide una acción y actualiza la pantalla."""
        code = self.code_var.get().strip()
        if not re.fullmatch(r"\d{6}", code):
            messagebox.showerror("Código inválido", "Ingresa exactamente seis dígitos.")
            self.code_entry.focus_set()
            return

        transaction_id = (
            "ENV-" + datetime.now().strftime("%Y%m%d-%H%M%S-")
            + uuid.uuid4().hex[:6].upper()
        )
        prediction = ""
        action = ""
        alerts: list[str] = []

        # Los códigos especiales se enrutan fuera de la clasificación binaria.
        if code.startswith("20"):
            prediction = "Insular"
            action = "Derivar a la ruta u operador insular"
            alerts.append("Galápagos está fuera del modelo Norte/Sur")
        elif code.startswith("90"):
            prediction = "Revisión manual"
            action = "Verificar ubicación y asignar la ruta manualmente"
            alerts.append("Zona postal no delimitada; el SVM no se aplica")
        elif code[:2] not in REGION_BY_PREFIX:
            prediction = "Sin asignar"
            action = "Detener el ruteo automático y verificar el prefijo"
            alerts.append("No existe una región asignada a este prefijo")
        else:
            # La decisión Norte/Sur procede del SVM lineal guardado.
            features = make_features(code)
            prediction = self.model.predict(features)[0]
            action = (
                "Derivar al centro operativo Norte"
                if prediction == "Norte"
                else "Derivar al centro operativo Sur"
            )

            # Las alertas señalan entradas fuera de referencia o predicciones dudosas.
            if code not in self.known_codes:
                alerts.append("Código no encontrado en el dataset de referencia")
            if prediction != REGION_BY_PREFIX[code[:2]]:
                alerts.append("Predicción distinta a la región del prefijo provincial")
            if alerts:
                action += " después de verificación operativa"

        self._show_result(transaction_id, code, prediction, action, alerts)
        self.code_var.set("")
        self.code_entry.focus_set()

    # ========================================================
    # 5. ACTUALIZAR RESULTADO E HISTORIAL
    # ========================================================

    def _show_result(self, transaction_id: str, code: str, prediction: str,
                     action: str, alerts: list[str]) -> None:
        """Presenta clase, alertas y recomendación; agrega la transacción al historial."""
        self.transaction_var.set(f"Transacción: {transaction_id}    |    Código: {code}")
        self.prediction_var.set(prediction)
        self.prediction_label.configure(
            foreground="#176b45" if prediction == "Norte" else
            "#a33a32" if prediction == "Sur" else "#9a6700"
        )
        self.action_var.set(f"Acción recomendada: {action}")

        alert_text = "; ".join(alerts) if alerts else "Ninguna"
        self.alert_var.set(f"Alertas: {alert_text}")
        self.alert_label.configure(foreground="#b42318" if alerts else "#067647")
        self.history.insert(
            "", 0,
            values=(transaction_id, code, prediction, action, alert_text),
            tags=(prediction if prediction in {"Norte", "Sur"} else "Especial",),
        )


# ============================================================
# 6. INICIAR LA APLICACIÓN DE ESCRITORIO
# ============================================================

def main() -> None:
    """Verifica archivos, carga el modelo y abre la ventana Tkinter."""
    if not MODEL_FILE.exists():
        messagebox.showerror(
            "Modelo no encontrado",
            "Entrena primero el SVM con src/entrenar_svm_lineal.py.",
        )
        return

    if not DATA_FILE.exists():
        messagebox.showerror(
            "Dataset no encontrado",
            "Prepara primero el dataset con src/preparar_dataset.py.",
        )
        return

    model = joblib.load(MODEL_FILE)
    known_codes = load_known_codes()
    root = tk.Tk()
    PostalSimulatorApp(root, model, known_codes)
    root.mainloop()


if __name__ == "__main__":
    main()
