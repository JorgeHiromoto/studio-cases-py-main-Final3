# 🏥 Insurance Company - Predicción de Renovación de Pólizas

## 📋 Descripción del Proyecto

Sistema de Machine Learning para predecir la probabilidad de que un cliente renueve su póliza de seguros. El proyecto incluye análisis exploratorio completo, entrenamiento de modelos de clasificación y una aplicación web interactiva desarrollada con Streamlit.

## 🎯 Objetivo

Predecir si un cliente renovará (`renewal = 1`) o no renovará (`renewal = 0`) su póliza de seguros basándose en:
- Historial de pagos y comportamiento
- Características demográficas
- Información de la póliza
- Score de suscripción

## 📊 Dataset

- **Registros:** 79,853 clientes
- **Características:** 12 features + 1 variable objetivo
- **Balanceo:** Dataset desbalanceado (93.74% renueva, 6.26% no renueva)

### Variables del Dataset

| Variable | Tipo | Descripción |
|----------|------|-------------|
| `id` | int | Identificador único del cliente |
| `perc_premium_paid_by_cash_credit` | float | Porcentaje de prima pagada en efectivo/crédito |
| `age_in_days` | int | Edad del cliente en días |
| `Income` | int | Ingresos del cliente |
| `Count_3-6_months_late` | float | Cantidad de pagos atrasados 3-6 meses |
| `Count_6-12_months_late` | float | Cantidad de pagos atrasados 6-12 meses |
| `Count_more_than_12_months_late` | float | Cantidad de pagos atrasados >12 meses |
| `application_underwriting_score` | float | Score de evaluación de suscripción |
| `no_of_premiums_paid` | int | Número de primas pagadas |
| `sourcing_channel` | object | Canal de origen (A, B, C, D, E) |
| `residence_area_type` | object | Tipo de residencia (Urban, Rural) |
| `premium` | int | Monto de la prima |
| `renewal` | int | **Variable Objetivo:** 0 = No renueva, 1 = Sí renueva |

## 🚀 Instalación y Configuración

### Prerrequisitos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### Paso 1: Crear Entorno Virtual

```bash
# Crear entorno virtual
python3 -m venv venv

# Activar entorno virtual
# En macOS/Linux:
source venv/bin/activate

# En Windows:
venv\Scripts\activate
```

### Paso 2: Instalar Dependencias

```bash
pip install -r requirements.txt
```

## 📁 Estructura del Proyecto

```
Caso de Estudio N°3 InsuranceCompany/
│
├── InsuranceCompany.csv              # Dataset original
├── venv/                             # Entorno virtual
│
├── analisis_exploratorio.py         # Script de análisis exploratorio
├── modelo_ml.py                      # Script de entrenamiento de modelos
├── app_streamlit.py                  # Aplicación web interactiva
│
├── README.md                         # Este archivo
├── requirements.txt                  # Dependencias del proyecto
├── ejecutar_todo.sh                  # Script para ejecutar todo el pipeline
├── .gitignore                        # Archivos a ignorar en Git
│
└── Archivos generados:
    ├── *.png                         # Visualizaciones (13 imágenes)
    ├── mejor_modelo.pkl              # Modelo entrenado
    ├── label_encoders.pkl            # Codificadores de variables categóricas
    ├── scaler.pkl                    # Escalador de features
    └── info_modelo.pkl               # Información y métricas del modelo
```

## 🔧 Uso del Sistema

### Opción 1: Ejecutar Todo el Pipeline (Recomendado)

```bash
chmod +x ejecutar_todo.sh
./ejecutar_todo.sh
```

### Opción 2: Ejecutar Scripts Individualmente

#### 1. Análisis Exploratorio

```bash
python analisis_exploratorio.py
```

**Salida:**
- 10 visualizaciones en formato PNG
- Estadísticas descriptivas en consola
- Análisis de correlaciones

#### 2. Entrenamiento de Modelos

```bash
python modelo_ml.py
```

**Salida:**
- 4 modelos entrenados: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- Comparación de métricas
- Selección automática del mejor modelo
- Archivos .pkl para uso posterior

#### 3. Aplicación Web Interactiva

```bash
streamlit run app_streamlit.py
```

**Acceso:** http://localhost:8501

## 🤖 Modelos de Machine Learning

Se entrenan y comparan 4 modelos de clasificación:

1. **Logistic Regression**
   - Modelo lineal simple
   - Rápido y eficiente
   - Baseline de comparación

2. **Decision Tree**
   - Modelo basado en árbol
   - Interpretable
   - Captura relaciones no lineales

3. **Random Forest**
   - Ensemble de árboles
   - Robusto contra overfitting
   - Alto rendimiento

4. **Gradient Boosting**
   - Boosting de árboles
   - Excelente rendimiento
   - Maneja bien datasets desbalanceados

### Métricas de Evaluación

- **Accuracy:** Precisión general del modelo
- **Precision:** Proporción de predicciones positivas correctas
- **Recall:** Capacidad de detectar casos positivos
- **F1-Score:** Media armónica de Precision y Recall
- **ROC-AUC:** Área bajo la curva ROC (métrica principal para selección)

## 📊 Aplicación Streamlit

La aplicación web incluye 4 secciones principales:

### 1. 🏠 Inicio
- Presentación del proyecto
- Estadísticas generales del dataset
- Descripción de funcionalidades

### 2. 📊 Análisis Exploratorio
- 10 visualizaciones interactivas
- Exploración de datos
- Estadísticas descriptivas
- Análisis de correlaciones

### 3. 🤖 Modelo ML
- Información del modelo seleccionado
- Métricas de rendimiento
- Visualizaciones del modelo
- Importancia de features
- Matriz de confusión

### 4. 🎯 Predicción
- Formulario interactivo para ingresar datos
- Predicción en tiempo real
- Probabilidades detalladas
- Gauge visual de probabilidad
- Nivel de riesgo
- Recomendaciones personalizadas

## 📈 Resultados Esperados

El modelo entrenado proporciona:

- **Alta precisión** en la predicción de renovación
- **ROC-AUC > 0.80** para manejo de clases desbalanceadas
- **Interpretabilidad** mediante importancia de features
- **Predicciones en tiempo real** mediante la app web

## 💡 Casos de Uso

1. **Retención de Clientes**
   - Identificar clientes en riesgo de no renovar
   - Implementar estrategias de retención proactivas

2. **Optimización de Marketing**
   - Focalizar campañas en clientes con baja probabilidad de renovación
   - Personalizar ofertas según perfil de riesgo

3. **Análisis de Negocio**
   - Entender factores que influyen en la renovación
   - Mejorar productos y servicios basándose en insights

4. **Planificación Financiera**
   - Proyectar ingresos futuros
   - Estimar tasa de retención

## 🛠️ Tecnologías Utilizadas

- **Python 3.x:** Lenguaje de programación
- **Pandas:** Manipulación de datos
- **NumPy:** Operaciones numéricas
- **Scikit-learn:** Machine Learning
- **Matplotlib/Seaborn:** Visualizaciones estáticas
- **Plotly:** Visualizaciones interactivas
- **Streamlit:** Aplicación web
- **Joblib:** Serialización de modelos

## 📝 Notas Importantes

1. **Dataset Desbalanceado:** El dataset tiene un fuerte desbalance (93.74% vs 6.26%). Por esto:
   - Se usa `class_weight='balanced'` en los modelos
   - ROC-AUC es la métrica principal de selección
   - Se priorizan Recall y F1-Score sobre Accuracy

2. **Preprocesamiento:**
   - Variables categóricas codificadas con LabelEncoder
   - Features escaladas con StandardScaler
   - Valores nulos tratados con mediana (numéricos) o moda (categóricos)

3. **Reproducibilidad:**
   - `random_state=42` en todas las operaciones aleatorias
   - Train/test split estratificado para mantener distribución

## 🔄 Mantenimiento y Actualización

Para actualizar el modelo con nuevos datos:

1. Reemplazar `InsuranceCompany.csv` con el nuevo dataset
2. Ejecutar `python modelo_ml.py` para reentrenar
3. Los archivos .pkl se actualizarán automáticamente

## 📞 Soporte

Para problemas o preguntas:
- Revisar la documentación completa
- Verificar que todas las dependencias estén instaladas
- Asegurar que el entorno virtual esté activado

## 📄 Licencia

Este proyecto es de uso educativo y de demostración.

## ✅ Checklist de Ejecución

- [ ] Entorno virtual creado y activado
- [ ] Dependencias instaladas (`pip install -r requirements.txt`)
- [ ] Análisis exploratorio ejecutado (`python analisis_exploratorio.py`)
- [ ] Modelo entrenado (`python modelo_ml.py`)
- [ ] Aplicación web funcionando (`streamlit run app_streamlit.py`)
- [ ] Predicciones probadas y validadas

---

**Desarrollado con ❤️ usando Python, Scikit-learn y Streamlit**
