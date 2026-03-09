# 📞 Telco Customer Churn - Análisis y Predicción

## 📋 Descripción del Proyecto

Este proyecto implementa un análisis completo de datos de **Customer Churn** (abandono de clientes) en una compañía de telecomunicaciones y desarrolla modelos de Machine Learning para predecir qué clientes tienen mayor probabilidad de abandonar el servicio.

## 🎯 Objetivos

- Realizar análisis exploratorio de datos (EDA) sobre el comportamiento de clientes
- Identificar patrones y factores que influyen en el churn
- Entrenar y evaluar múltiples modelos de Machine Learning
- Crear una aplicación web interactiva con Streamlit
- Predecir la probabilidad de churn de clientes individuales
- Proporcionar insights accionables para estrategias de retención

## 📊 ¿Qué es el Customer Churn?

El **Customer Churn** (tasa de abandono) es el porcentaje de clientes que dejan de usar un servicio durante un período determinado. Predecir el churn es crítico porque:

- 💰 **Costo**: Adquirir un nuevo cliente cuesta 5-25x más que retener uno existente
- 📈 **Revenue**: Los clientes leales generan más ingresos a largo plazo
- 🎯 **Focalización**: Permite intervenciones proactivas dirigidas
- 📊 **Insights**: Revela problemas en productos/servicios

## 📊 Dataset

El dataset **TelcoCustomerChurn.csv** contiene información de 7,043 clientes con las siguientes características:

### Variables Demográficas
- `customerID`: ID único del cliente
- `gender`: Género (Male/Female)
- `SeniorCitizen`: Si es ciudadano mayor (1/0)
- `Partner`: Tiene pareja (Yes/No)
- `Dependents`: Tiene dependientes (Yes/No)

### Servicios de Telefonía
- `PhoneService`: Servicio telefónico (Yes/No)
- `MultipleLines`: Múltiples líneas (Yes/No/No phone service)

### Servicios de Internet
- `InternetService`: Tipo de servicio (DSL/Fiber optic/No)
- `OnlineSecurity`: Seguridad online (Yes/No/No internet service)
- `OnlineBackup`: Backup online (Yes/No/No internet service)
- `DeviceProtection`: Protección de dispositivos (Yes/No/No internet service)
- `TechSupport`: Soporte técnico (Yes/No/No internet service)
- `StreamingTV`: Streaming TV (Yes/No/No internet service)
- `StreamingMovies`: Streaming películas (Yes/No/No internet service)

### Información de la Cuenta
- `tenure`: Meses de permanencia con la compañía
- `Contract`: Tipo de contrato (Month-to-month/One year/Two year)
- `PaperlessBilling`: Facturación sin papel (Yes/No)
- `PaymentMethod`: Método de pago
- `MonthlyCharges`: Cargos mensuales en dólares
- `TotalCharges`: Cargos totales en dólares

### Variable Objetivo
- `Churn`: Si el cliente abandonó el servicio (Yes/No)

## 🚀 Instalación y Configuración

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
Caso de Estudio N°2 TelcoCustomerChurn/
│
├── TelcoCustomerChurn.csv      # Dataset original
├── venv/                       # Entorno virtual
│
├── analisis_exploratorio.py   # Script de EDA
├── modelo_ml.py                # Entrenamiento de modelos ML
├── app_streamlit.py            # Aplicación web interactiva
│
├── README.md                   # Este archivo
├── requirements.txt            # Dependencias del proyecto
├── ejecutar_todo.sh            # Script de ejecución automatizada
│
└── [Archivos generados]
    ├── mejor_modelo.pkl        # Modelo entrenado
    ├── label_encoders.pkl      # Encoders para variables categóricas
    ├── scaler.pkl              # Scaler para normalización
    ├── info_modelo.pkl         # Información del modelo
    └── *.png                   # Visualizaciones generadas
```

## 🔧 Uso

### Paso 1: Análisis Exploratorio

Ejecuta el análisis exploratorio de datos:

```bash
python analisis_exploratorio.py
```

### Paso 2: Entrenamiento del Modelo

Entrena y evalúa los modelos de Machine Learning:

```bash
python modelo_ml.py
```

### Paso 3: Ejecutar la Aplicación Web

Inicia la aplicación Streamlit:

```bash
streamlit run app_streamlit.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

### Opción Alternativa: Script Automatizado

Ejecuta todo el pipeline con un solo comando:

```bash
./ejecutar_todo.sh
```

## 🎨 Características de la Aplicación

### 🏠 Inicio
- Descripción del proyecto y del problema de churn
- Estadísticas generales del dataset
- Métricas clave de churn

### 📈 Análisis Exploratorio
- Vista General con estadísticas descriptivas
- Análisis de Churn por diferentes dimensiones
- Análisis de Servicios contratados
- Análisis Financiero (cargos vs churn)

### 🤖 Modelo ML
- Métricas de rendimiento
- Comparación de modelos
- Matriz de confusión
- Curvas ROC y Precision-Recall
- Importancia de características

### 🔮 Predicción de Churn
- Formulario interactivo para predicción
- Probabilidad de churn en tiempo real
- Nivel de riesgo (Alto/Medio/Bajo)
- Recomendaciones accionables

## 📊 Modelos de Machine Learning

### Algoritmos Implementados

1. **Regresión Logística**: Modelo baseline interpretable
2. **Árbol de Decisión**: Captura relaciones no lineales
3. **Random Forest**: Ensemble robusto
4. **Gradient Boosting**: Alto rendimiento

### Métricas de Evaluación

- **Accuracy**: Precisión general
- **Precision**: Proporción de predicciones positivas correctas
- **Recall**: Proporción de casos positivos detectados (¡crítico para churn!)
- **F1-Score**: Media armónica de precision y recall
- **ROC-AUC**: Capacidad de discriminación

## 🛠️ Tecnologías Utilizadas

- **Python 3.x**
- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas
- **Scikit-learn**: Machine Learning
- **Matplotlib & Seaborn**: Visualizaciones estáticas
- **Plotly**: Visualizaciones interactivas
- **Streamlit**: Aplicación web
- **Joblib**: Serialización de modelos

## 📝 Notas Importantes

1. **Antes de ejecutar la app**: Asegúrate de haber ejecutado `modelo_ml.py`
2. **Entorno virtual**: Siempre activa el entorno antes de ejecutar scripts
3. **Recall**: Es la métrica más importante en problemas de churn

## 🔍 Próximos Pasos

- Implementar técnicas de balanceo de clases (SMOTE)
- Probar algoritmos avanzados (XGBoost, LightGBM)
- Realizar feature engineering avanzado
- Optimizar hiperparámetros

---

**Desarrollado con ❤️ para optimizar la retención de clientes**
