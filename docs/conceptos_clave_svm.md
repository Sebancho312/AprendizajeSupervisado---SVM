# Conceptos clave del modelo SVM lineal

## 1. Problema de clasificación

El objetivo es asignar a cada código postal ecuatoriano una de dos clases: **Norte** o **Sur**. Galápagos (`Insular`) se conserva aparte y no participa en el entrenamiento binario. Los cuatro registros sin provincia se excluyen.

La región se deriva de la provincia usando la agrupación acordada en el proyecto. La provincia no se entrega como variable al modelo.

## 2. SVM (Support Vector Machine)

SVM significa *máquina de vectores de soporte*. Es un método supervisado que aprende una frontera para separar ejemplos de clases distintas. En la versión lineal, la frontera es un hiperplano:

\[
w^T x + b = 0
\]

- `x` es el vector de características de un código postal.
- `w` contiene los pesos que aprende el modelo.
- `b` es el término independiente o sesgo.
- El signo de `w^T x + b` determina a qué lado de la frontera cae el ejemplo.

En dos dimensiones la frontera sería una recta; con muchas variables se denomina hiperplano.

## 3. Margen y vectores de soporte

El **margen** es la distancia entre la frontera y los ejemplos más cercanos de cada clase. SVM busca una separación que mantenga un margen amplio sin ignorar los errores permitidos.

Los **vectores de soporte** son los ejemplos de entrenamiento que quedan más cerca de la frontera o dentro de ella. Son especialmente relevantes porque determinan la posición de la frontera aprendida.

## 4. Función objetivo y parámetro `C`

Una forma común de expresar el objetivo de SVM lineal es:

\[
\min_{w,b}\; \frac{1}{2}\lVert w\rVert^2 + C\sum_i \max(0, 1-y_i(w^T x_i+b))
\]

Aquí `y_i` representa la clase codificada como `-1` o `+1`; el término `max(0, ...)` es la pérdida hinge. `C` controla el equilibrio entre margen amplio y penalización por errores o ejemplos dentro del margen.

- Un `C` mayor penaliza más las violaciones del margen; puede ajustar más la frontera a los datos de entrenamiento.
- Un `C` menor permite más violaciones a cambio de una frontera más regularizada.
- El proyecto usa Grid Search para comparar varios valores de `C` y opciones de `class_weight`; se selecciona por F1 macro promedio en validación cruzada.

## 5. Kernel lineal

Un **kernel** define cómo compara el modelo los ejemplos. El kernel lineal usa el producto interno entre vectores y aprende una frontera lineal en el espacio de características. El proyecto utiliza exclusivamente `SVC(kernel="linear")`; no usa kernels RBF, polinomial ni sigmoid.

## 6. Codificación One-Hot de los seis dígitos

Un código postal se conserva como texto porque es un identificador, no una cantidad. Cada posición se separa (`d1` a `d6`) y cada dígito se codifica como categoría mediante **One-Hot Encoding**.

Por ejemplo, el dígito `3` se representa con un vector de diez posiciones cuyo valor activo está en la categoría 3. Así, el modelo no interpreta que el dígito `8` es numéricamente cuatro veces el `2`. El pipeline aplica la codificación y después el SVM, evitando tratar el código completo como una magnitud continua.

## 7. Clasificador frente a score de decisión

El SVM calcula un **score de margen** respecto de su frontera. Ese score ayuda a decidir la clase, pero no es por sí mismo una probabilidad. Un margen de `0.8` no significa automáticamente que haya un 80% de probabilidad.

## 8. Calibración sigmoid de scores

El pipeline aplica `CalibratedClassifierCV` con método `sigmoid` y validación cruzada de tres particiones. La calibración aprende una transformación del score para producir estimaciones que pueden interpretarse como probabilidades aproximadas.

La calibración no hace que una predicción sea segura ni garantiza que una probabilidad sea exacta en todos los datos futuros. Las probabilidades deben describirse como **estimaciones calibradas**, no como certezas.

## 9. Pipeline

Un **pipeline** encadena preparación y modelo en una sola unidad:

1. Recibe las seis columnas categóricas del código.
2. Aplica One-Hot Encoding.
3. Ajusta o ejecuta el SVM lineal calibrado.

Usar el mismo pipeline al entrenar y predecir reduce el riesgo de aplicar transformaciones distintas en el simulador.

## 10. Separación de entrenamiento, validación y prueba

- **Entrenamiento (70%)**: el SVM aprende su frontera.
- **Validación (15%)**: ofrece una evaluación separada durante el flujo de desarrollo. En la configuración actual no se utiliza para seleccionar entre modelos, pues solo hay un método y una configuración fija.
- **Prueba (15%)**: se reserva para estimar el rendimiento en ejemplos no usados para ajustar el modelo.

La separación es estratificada para conservar aproximadamente la proporción Norte/Sur en cada bloque. Después de medir validación y prueba con el modelo entrenado en train, el artefacto final se reajusta usando train+validación; el conjunto de prueba no entra en ese reajuste.

## 11. Métricas que aparecen en los resultados

Sea `TP` los Norte correctamente predichos, `TN` los Sur correctamente predichos, `FP` los Sur clasificados como Norte y `FN` los Norte clasificados como Sur.

- **Accuracy**: proporción de todas las predicciones correctas.
- **Precision Norte**: de lo predicho como Norte, proporción que realmente era Norte: `TP / (TP + FP)`.
- **Recall Norte**: de los Norte reales, proporción encontrada: `TP / (TP + FN)`.
- **F1 Norte**: media armónica entre precision y recall de Norte.
- **F1 macro**: F1 calculado para cada clase y promediado dando el mismo peso a Norte y Sur.
- **F1 ponderado**: promedio de F1 por clase ponderado por su cantidad de casos.
- **ROC AUC**: mide qué tan bien se ordenan los ejemplos positivos sobre los negativos a través de umbrales.
- **Brier score**: promedio del error cuadrático de las probabilidades; más bajo es mejor. Debe leerse considerando que son probabilidades calibradas y que el dataset tiene una estructura determinista por provincia.
- **Matriz de confusión**: conteo de aciertos y tipos de error para cada clase.

Ninguna métrica sustituye la revisión de los datos, del etiquetado ni del propósito operativo.

## 12. Simulación de decisión

El simulador recibe un código postal, lo transforma con el mismo pipeline y reporta la clase predicha y los scores estimados Norte/Sur. Después sugiere derivarlo al centro operativo correspondiente. Si el código no aparece en la lista, si el score máximo cae bajo 70% o si contradice la asignación regional del prefijo, informa una alerta para revisión humana.

Galápagos y las zonas no delimitadas se envían por rutas especiales sin pasarlas al clasificador binario. La simulación demuestra el uso de una predicción, pero no se conecta a una operación postal real.

## 13. Limitación estructural del dataset

En estos datos, los dos primeros dígitos identifican la provincia y la etiqueta Norte/Sur se asignó a partir de la provincia. Por eso la relación objetivo ya está codificada en el prefijo postal. El SVM puede aprender esa relación y obtener buenas métricas, pero no se debe concluir que supera a una regla directa por prefijo ni que aporta una ganancia comercial real.

Además, los registros del dataset no son necesariamente transacciones independientes: códigos con el mismo prefijo comparten la misma asignación regional. Una división aleatoria por filas puede colocar códigos de provincias o prefijos relacionados en varios bloques. Los resultados describen este dataset y su regla de etiquetado; no validan por sí solos el ruteo en producción.

## 14. Términos de implementación

- **`SVC`**: implementación de Support Vector Classifier de scikit-learn.
- **`kernel="linear"`**: selecciona la frontera lineal permitida en este proyecto.
- **`C=1.0`**: nivel de regularización configurado.
- **`random_state=42`**: semilla usada para reproducir componentes aleatorios compatibles.
- **`joblib`**: biblioteca usada para guardar y cargar el pipeline entrenado.
- **`dataset_postal_etiquetado.csv`**: tabla preparada con características, datos geográficos y etiqueta regional.
- **`svm_lineal_postal.joblib`**: pipeline que utiliza el simulador.

## 15. Pantalla interactiva de simulación

`src/app_interactiva.py` crea una ventana de escritorio con Tkinter. Permite ingresar un código postal, generar un ID de transacción y mostrar únicamente la clase Norte/Sur, las alertas, la acción recomendada y el historial de la sesión. No requiere navegador ni servidor local.

Se señala como anomalía un código ausente del dataset de referencia o una predicción que contradiga la región del prefijo. Los prefijos especiales Galápagos (`20`) y zona no delimitada (`90`) siguen rutas de excepción y no se envían a la clasificación binaria. La pantalla simula una operación; no procesa transacciones postales reales.

## 16. Grid Search

`GridSearchCV` compara una cuadrícula definida de hiperparámetros del SVM. En este proyecto busca `C` en `{0.1, 1, 10, 100}` y `class_weight` en `{None, balanced}`. Cada combinación se evalúa con validación cruzada estratificada de cinco particiones y se elige la de mayor F1 macro.

La búsqueda inicial usa solo el conjunto de entrenamiento. Después de evaluar con validación y prueba, la búsqueda final se vuelve a ajustar sobre train+validación; el conjunto de prueba no participa en seleccionar parámetros ni en entrenar el modelo final. Las puntuaciones de cada combinación quedan en `resultados/grid_search_svm.csv`.
