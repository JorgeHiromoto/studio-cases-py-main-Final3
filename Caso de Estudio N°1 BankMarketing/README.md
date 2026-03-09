# Bank Marketing - Análisis y Predicción

## Descripción del Proyecto

Este proyecto implementa un análisis completo de datos de marketing bancario y desarrolla modelos de Machine Learning para predecir si un cliente suscribirá un depósito a plazo.

## Objetivos

- Realizar análisis exploratorio de datos (EDA)
- Entrenar y evaluar múltiples modelos de Machine Learning
- Crear una aplicación web interactiva con Streamlit
- Predecir la probabilidad de conversión de clientes

## Dataset

El dataset **BankMarketing.csv** contiene información sobre campañas de marketing de un banco portugués con las siguientes características:

### Variables del Cliente
- `age`: Edad del cliente
- `job`: Tipo de trabajo
- `marital`: Estado civil
- `education`: Nivel educativo
- `default`: ¿Tiene crédito en default?
- `housing`: ¿Tiene préstamo hipotecario?
- `loan`: ¿Tiene préstamo personal?

### Variables de la Campaña
- `contact`: Tipo de contacto
- `month`: Mes del último contacto
- `day_of_week`: Día de la semana
- `duration`: Duración de la llamada (segundos)
- `campaign`: Número de contactos en esta campaña
- `pdays`: Días desde el último contacto
- `previous`: Contactos anteriores
- `poutcome`: Resultado de la campaña anterior

### Indicadores Económicos
- `emp.var.rate`: Tasa de variación del empleo
- `cons.price.idx`: Índice de precios al consumo
- `cons.conf.idx`: Índice de confianza del consumidor
- `euribor3m`: Tasa Euribor a 3 meses
- `nr.employed`: Número de empleados

### Variable Objetivo
- `y`: ¿El cliente suscribió un depósito a plazo? (yes/no)

## Instalación y Configuración

### 1. Activar el entorno virtual

```bash
# En macOS/Linux
source venv/bin/activate

# En Windows
venv\Scripts\activate
```

### 2. Instalar dependencias (ya instaladas)

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly joblib pillow
```

## 📁 Estructura del Proyecto

```
Caso de Estudio N°1 BankMarketing/
│
├── BankMarketing.csv           # Dataset original
├── venv/                       # Entorno virtual
│
├── analisis_exploratorio.py   # Script de EDA
├── modelo_ml.py                # Entrenamiento de modelos ML
├── app_streamlit.py            # Aplicación web interactiva
│
├── README.md                   # Este archivo
├── requirements.txt            # Dependencias del proyecto
│
└── [Archivos generados]
    ├── mejor_modelo.pkl        # Modelo entrenado
    ├── label_encoders.pkl      # Encoders para variables categóricas
    ├── scaler.pkl              # Scaler para normalización
    ├── info_modelo.pkl         # Información del modelo
    └── *.png                   # Visualizaciones generadas
```

## Uso

### Paso 1: Análisis Exploratorio

Ejecuta el análisis exploratorio de datos:

```bash
python analisis_exploratorio.py
```

Este script:
- Analiza la estructura del dataset
- Genera estadísticas descriptivas
- Crea visualizaciones de las variables principales
- Identifica patrones y correlaciones

**Salidas generadas:**
- `visualizacion_objetivo.png`
- `visualizacion_edad.png`
- `visualizacion_correlacion.png`
- `visualizacion_trabajos.png`

### Paso 2: Entrenamiento del Modelo

Entrena y evalúa los modelos de Machine Learning:

```bash
python modelo_ml.py
```

Este script:
- Preprocesa los datos (encoding, scaling)
- Entrena 4 modelos diferentes:
  - Regresión Logística
  - Árbol de Decisión
  - Random Forest
  - Gradient Boosting
- Evalúa y compara el rendimiento
- Guarda el mejor modelo

**Salidas generadas:**
- `mejor_modelo.pkl`
- `label_encoders.pkl`
- `scaler.pkl`
- `info_modelo.pkl`
- `comparacion_modelos.png`
- `matriz_confusion.png`
- `curva_roc.png`
- `importancia_caracteristicas.png`

### Paso 3: Ejecutar la Aplicación Web

Inicia la aplicación Streamlit:

```bash
streamlit run app_streamlit.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

## Características de la Aplicación

### Inicio
- Descripción del proyecto
- Estadísticas generales del dataset
- Guía de uso

### Análisis Exploratorio
- **Vista General**: Estadísticas y primeras filas
- **Distribuciones**: Gráficos de distribución de variables
- **Correlaciones**: Análisis de relaciones entre variables
- **Gráficos Avanzados**: Análisis de conversión por diferentes segmentos

### Modelo ML
- Métricas de rendimiento del modelo
- Comparación entre modelos
- Matriz de confusión
- Curva ROC
- Importancia de características

### Predicción
- Formulario interactivo para ingresar datos
- Predicción en tiempo real
- Visualización de probabilidades
- Interpretación de resultados

## Modelos de Machine Learning

### Algoritmos Implementados

1. **Regresión Logística**
   - Modelo base, rápido y interpretable
   - Bueno para establecer un baseline

2. **Árbol de Decisión**
   - Fácil de interpretar
   - Captura relaciones no lineales

3. **Random Forest**
   - Ensemble de árboles
   - Reduce overfitting
   - Proporciona importancia de características

4. **Gradient Boosting**
   - Modelo de boosting
   - Alto rendimiento
   - Buena generalización

### Métricas de Evaluación

- **Accuracy**: Precisión general del modelo
- **F1-Score**: Balance entre precisión y recall
- **ROC-AUC**: Área bajo la curva ROC
- **Matriz de Confusión**: TP, TN, FP, FN

## Tecnologías Utilizadas

- **Python 3.x**
- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas
- **Scikit-learn**: Machine Learning
- **Matplotlib & Seaborn**: Visualizaciones estáticas
- **Plotly**: Visualizaciones interactivas
- **Streamlit**: Aplicación web
- **Joblib**: Serialización de modelos

## Resultados Esperados

El modelo entrenado puede:
- Predecir con alta precisión si un cliente suscribirá
- Identificar las características más importantes
- Ayudar a optimizar campañas de marketing
- Segmentar clientes por probabilidad de conversión

## Contribuciones

Este proyecto fue desarrollado como caso de estudio para análisis de marketing bancario.

## Notas Importantes

1. **Antes de ejecutar la app**: Asegúrate de haber ejecutado `modelo_ml.py` para generar los modelos
2. **Entorno virtual**: Siempre activa el entorno virtual antes de ejecutar los scripts
3. **Dependencias**: Todas las librerías necesarias están instaladas en el entorno virtual

## Próximos Pasos

- Implementar técnicas de balanceo de clases (SMOTE)
- Probar nuevos algoritmos (XGBoost, LightGBM)
- Realizar feature engineering avanzado
- Implementar validación cruzada
- Optimizar hiperparámetros con GridSearch
