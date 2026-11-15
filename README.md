# Predict Future Sales EDA

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Análisis exploratorio de ventas históricas para preparar un modelo de pronóstico de ventas mensuales utilizando datos de Kaggle.

**Proyecto #1 – Product Development** · Autor: Luis Rivas

## Objetivo

Comprender la estructura, la calidad y el comportamiento de las ventas históricas de una cadena de tiendas, como base para una etapa posterior de pronóstico de las **ventas mensuales por tienda y producto** (`item_cnt_month`). Este proyecto cubre únicamente el análisis exploratorio (EDA); no incluye el entrenamiento de modelos.

## Dataset

Se utiliza el dataset de la competencia [Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data) de Kaggle, con ventas diarias de enero de 2013 a octubre de 2015.

| Archivo | Contenido |
|---|---|
| `sales_train.csv` | Ventas diarias por tienda y producto (2,935,849 registros) |
| `items.csv` | Catálogo de productos y su categoría |
| `item_categories.csv` | Nombres de las categorías |
| `shops.csv` | Nombres de las tiendas |
| `test.csv` | Combinaciones tienda-producto a pronosticar |
| `sample_submission.csv` | Formato de envío de la competencia |

> **Los archivos CSV originales no se publican en este repositorio.** La carpeta `data/` está excluida en `.gitignore`; solo se versionan los archivos `.gitkeep` que conservan la estructura de carpetas.

## Herramientas

- Python 3.11 y Conda (Anaconda), con el entorno `env_predict_future_sales`
- pandas, NumPy, Matplotlib, Seaborn, SciPy y statsmodels
- Jupyter / VS Code
- Estructura de proyecto [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) v2.3.0
- Git y GitHub

## Estructura del proyecto

```
├── data
│   ├── external        <- Datos de fuentes externas (sin uso por ahora)
│   ├── interim         <- Datos intermedios transformados (sin uso por ahora)
│   ├── processed       <- Datos finales para modelado (sin uso por ahora)
│   └── raw             <- Los seis CSV originales de Kaggle (no se publican)
├── docs                <- Documentación del proyecto
├── models              <- Modelos entrenados (etapas posteriores)
├── notebooks
│   └── 01_exploratory_data_analysis.ipynb   <- Notebook principal del EDA
├── references          <- Material de referencia
├── reports
│   └── figures         <- Figuras para reportes
├── predict_future_sales  <- Módulo de Python generado por la plantilla
├── environment.yml     <- Definición del entorno Conda
├── Makefile            <- Comandos de apoyo (crear o actualizar el entorno)
├── pyproject.toml      <- Configuración del proyecto y del módulo
└── README.md
```

## Cómo reproducir el análisis

### 1. Crear el entorno Conda

Desde la carpeta raíz del proyecto:

```bash
conda env create -f environment.yml
conda activate env_predict_future_sales
```

El archivo `environment.yml` usa el canal `defaults` e instala el módulo del proyecto en modo editable (`-e .`), por lo que el comando debe ejecutarse desde la raíz del repositorio.

### 2. Registrar el kernel de Jupyter

```bash
python -m ipykernel install --user --name env_predict_future_sales --display-name "Python 3.11 (env_predict_future_sales)"
```

### 3. Descargar los datos

1. Inicia sesión en Kaggle y acepta las reglas de la competencia *Predict Future Sales*.
2. Descarga manualmente los seis archivos CSV desde la pestaña **Data**.
3. Colócalos, sin modificar sus nombres, en la carpeta `data/raw/` del proyecto:

```
data/raw/
├── item_categories.csv
├── items.csv
├── sales_train.csv
├── sample_submission.csv
├── shops.csv
└── test.csv
```

### 4. Ejecutar el notebook

1. Abre `notebooks/01_exploratory_data_analysis.ipynb` en VS Code o en Jupyter Lab (`jupyter lab` desde la raíz del proyecto).
2. Selecciona el kernel **Python 3.11 (env_predict_future_sales)**.
3. Ejecuta todas las celdas en orden (*Run All*).

El notebook localiza la raíz del proyecto buscando el archivo `pyproject.toml`, por lo que las rutas a `data/raw/` funcionan sin modificar ninguna ruta absoluta. La ejecución completa tarda aproximadamente un minuto.

## Contenido del análisis

| Sección | Contenido |
|---|---|
| 1. Configuración del entorno | Librerías, versión de Python y rutas del proyecto |
| 2. Comprensión inicial del dataset | Carga de los archivos, descripción de columnas, variable objetivo y rango temporal |
| 3. Validación de la estructura | Tipos de datos, formato de fechas, frecuencia temporal y cobertura por tienda |
| 4. Valores faltantes y duplicados | Nulos, valores inválidos, devoluciones, duplicados y posibles tiendas repetidas |
| 5. Análisis descriptivo | Ingresos, estadísticas descriptivas y ventas por producto, categoría, sucursal y periodo |
| 6. Exploración temporal | Evolución mensual, tendencia, estacionalidad, picos y día de la semana |
| 7. Comparaciones y valores atípicos | Sucursales, productos y categorías; método IQR y revisión de casos extremos |
| 8. Visualizaciones complementarias | Barras, histogramas, boxplots y mapas de calor |
| 9. ACF y PACF | Autocorrelación de las ventas totales (mensuales y diarias), una sucursal, un producto y una combinación tienda-producto |
| 10. Insights y conclusiones | Variables relevantes, cobertura histórica de `test.csv`, calidad de los datos y conclusiones |

### Resultados principales

- Las unidades vendidas muestran una tendencia general decreciente: el promedio mensual pasa de 130,228 unidades en 2013 a 76,458 en 2015 (10 meses), con máximos en diciembre de 2013 y 2014.
- Las ventas se concentran: las 10 sucursales con más ingresos reúnen el 42.74% del total y las 10 categorías principales el 64.09%.
- Las ventas del mes anterior (rezago 1) muestran la autocorrelación más consistente en las series mensuales, y los datos diarios presentan un ciclo semanal.
- El 52.01% de las parejas tienda-producto de `test.csv` tiene historial en el entrenamiento; el 47.99% no tiene ventas previas de esa combinación.
- Los datos no tienen valores nulos, pero quedan decisiones pendientes antes del modelado: un precio inválido, valores extremos, devoluciones y posibles tiendas duplicadas.

El detalle de cada resultado, sus limitaciones y las decisiones pendientes se encuentra en el notebook.
