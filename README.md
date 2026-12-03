# Proyecto postal Ecuador: SVM lineal y simulación interactiva

Carpeta autocontenida del proyecto. Utiliza SVM con kernel lineal para clasificar Norte/Sur e incluye una pantalla interactiva para simular decisiones operativas. La región se asigna a partir de las provincias definidas previamente; Galápagos se maneja como clase especial `Insular` y queda fuera de la clasificación binaria.

## Estructura

- `data/geonames_ec_base.csv`: copia aislada del CSV GeoNames etiquetado que estaba disponible en la carpeta de trabajo.
- `data/dataset_postal_etiquetado.csv`: datos con la región recalculada desde el nombre de provincia.
- `src/preparar_dataset.py`: regenera la etiqueta Norte/Sur/Insular y valida los códigos.
- `src/entrenar_svm_lineal.py`: prepara variables, divide los datos, entrena/evalúa el SVM lineal y guarda artefactos.
- `resultados/grid_search_svm.csv`: resultados de las combinaciones de hiperparámetros evaluadas.
- `src/simulador_postal.py`: toma un código postal y simula predicción, alertas y ruteo.
- `src/app_interactiva.py`: ventana de escritorio Tkinter para simular transacciones con el SVM lineal.
- `docs/conceptos_clave_svm.md`: conceptos del SVM, sus métricas y limitaciones.
- `requirements.txt`: bibliotecas necesarias para entrenar los modelos y abrir la pantalla.
- `resultados/`: métricas, matrices de confusión, resumen, metadata y modelos guardados.

## Ejecución

Abre PowerShell en `proyecto_postales_svm` y ejecuta:

```powershell
python .\src\preparar_dataset.py
python .\src\entrenar_svm_lineal.py
python .\src\app_interactiva.py
```

Instala las dependencias con `python -m pip install -r .\requirements.txt`. La aplicación abre una ventana de escritorio Tkinter; no usa navegador ni servidor local. Tkinter viene incluido en la distribución habitual de Python para Windows. La ventana muestra solo la clase Norte/Sur, sin probabilidades. El simulador de terminal `src/simulador_postal.py` también permanece disponible para el SVM.

## Variables y método

El código postal se conserva como texto y se separa en seis dígitos categóricos. One-Hot Encoding evita que el SVM interprete cada dígito como una cantidad. El clasificador usa `SVC(kernel="linear", C=1.0)` y scores calibrados con sigmoid.

La evaluación usa separación estratificada 70% entrenamiento, 15% validación y 15% prueba. Grid Search compara `C` y `class_weight` usando F1 macro y validación cruzada estratificada de cinco particiones, solo sobre entrenamiento. Tras evaluar, vuelve a buscar la configuración con train+validación y mantiene test apartado para la medición final. Las combinaciones se guardan en `resultados/grid_search_svm.csv`.

## Fuente y limitaciones

El archivo ZIP original no está en la carpeta de trabajo. La copia incluida proviene del CSV GeoNames etiquetado que sí estaba disponible; el script vuelve a calcular `region` desde `admin_name1` e ignora la etiqueta regional preexistente. Los cuatro registros sin provincia ya habían sido excluidos de ese CSV disponible, por lo que no se pueden recuperar desde esta copia. Antes de entregar públicamente, conservar la atribución y licencia de GeoNames correspondientes a la fuente original.

Los dos primeros dígitos identifican la provincia y la clase Norte/Sur se asignó por provincia. El SVM aprende una relación ya presente en el diseño de las etiquetas; las métricas no demuestran que aporte una ventaja operativa frente a la regla directa por prefijo.
