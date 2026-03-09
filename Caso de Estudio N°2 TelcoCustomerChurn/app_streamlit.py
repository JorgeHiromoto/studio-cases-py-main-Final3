import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Telco Customer Churn Analysis",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos personalizados
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2c3e50;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #e74c3c, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495e;
        padding: 0.5rem;
        border-left: 5px solid #e74c3c;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #e74c3c;
    }
    </style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="main-header">📞 Telco Customer Churn - Análisis y Predicción</h1>', 
            unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Navegación")
pagina = st.sidebar.radio(
    "Selecciona una sección:",
    ["🏠 Inicio", "📈 Análisis Exploratorio", "🤖 Modelo ML", "🔮 Predicción de Churn"]
)

# Función para cargar datos
@st.cache_data
def cargar_datos():
    try:
        df = pd.read_csv('TelcoCustomerChurn.csv')
        return df
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        return None

# Función para cargar modelo
@st.cache_resource
def cargar_modelo():
    try:
        modelo = joblib.load('mejor_modelo.pkl')
        encoders = joblib.load('label_encoders.pkl')
        scaler = joblib.load('scaler.pkl')
        info = joblib.load('info_modelo.pkl')
        return modelo, encoders, scaler, info
    except Exception as e:
        st.warning(f"⚠️ Modelos no encontrados. Ejecuta primero 'modelo_ml.py'")
        return None, None, None, None

# ============================================================================
# PÁGINA: INICIO
# ============================================================================
if pagina == "🏠 Inicio":
    st.markdown('<div class="sub-header">📋 Descripción del Proyecto</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.write("""
        ### 🎯 Objetivo
        Este proyecto analiza el comportamiento de clientes de una compañía de telecomunicaciones 
        para predecir el **Customer Churn** (abandono de clientes).
        
        ### 📊 ¿Qué es el Churn?
        El **Churn** es la tasa de clientes que dejan de usar un servicio en un período determinado. 
        Predecir el churn permite:
        - 🎯 Identificar clientes en riesgo de abandonar
        - 💰 Implementar estrategias de retención
        - 📈 Reducir costos de adquisición
        - 🤝 Mejorar la satisfacción del cliente
        
        ### 📊 Dataset
        El dataset contiene información sobre:
        - **Demografía**: Género, edad, dependientes
        - **Servicios**: Teléfono, Internet, TV, películas
        - **Cuenta**: Tipo de contrato, método de pago, facturación
        - **Uso**: Meses de permanencia (tenure), cargos mensuales
        
        ### 🤖 Modelos Utilizados
        - Regresión Logística
        - Árbol de Decisión
        - Random Forest
        - Gradient Boosting
        
        ### 📚 Tecnologías
        - Python (pandas, scikit-learn, matplotlib, seaborn)
        - Streamlit para la interfaz web
        - Machine Learning para predicciones
        """)
    
    with col2:
        st.info("""
        **📌 Instrucciones**
        
        1. Explora los datos en Análisis Exploratorio
        2. Revisa el rendimiento del modelo ML
        3. Realiza predicciones de churn
        """)
        
        # Mostrar estadísticas básicas
        df = cargar_datos()
        if df is not None:
            st.metric("Total de Clientes", f"{len(df):,}")
            
            churn_count = (df['Churn'] == 'Yes').sum()
            churn_rate = churn_count / len(df) * 100
            st.metric("Tasa de Churn", f"{churn_rate:.2f}%")
            
            st.metric("Clientes que Abandonaron", f"{churn_count:,}")

# ============================================================================
# PÁGINA: ANÁLISIS EXPLORATORIO
# ============================================================================
elif pagina == "📈 Análisis Exploratorio":
    st.markdown('<div class="sub-header">📊 Análisis Exploratorio de Datos</div>', 
                unsafe_allow_html=True)
    
    df = cargar_datos()
    
    if df is not None:
        # Tabs para organizar el contenido
        tab1, tab2, tab3, tab4 = st.tabs(
            ["📋 Vista General", "📊 Churn Analysis", "💼 Servicios", "💰 Análisis Financiero"]
        )
        
        # TAB 1: Vista General
        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Clientes", f"{len(df):,}")
            with col2:
                churn_yes = (df['Churn'] == 'Yes').sum()
                st.metric("Clientes Churn", f"{churn_yes:,}")
            with col3:
                churn_no = (df['Churn'] == 'No').sum()
                st.metric("Clientes Activos", f"{churn_no:,}")
            with col4:
                churn_rate = churn_yes / len(df) * 100
                st.metric("Tasa de Churn", f"{churn_rate:.1f}%")
            
            st.subheader("📋 Primeras filas del dataset")
            st.dataframe(df.head(20), use_container_width=True)
            
            st.subheader("📊 Estadísticas Descriptivas")
            st.dataframe(df.describe(), use_container_width=True)
            
            st.subheader("🔤 Información de Columnas")
            info_df = pd.DataFrame({
                'Columna': df.columns,
                'Tipo': df.dtypes.values,
                'No Nulos': df.count().values,
                'Valores Únicos': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(info_df, use_container_width=True)
        
        # TAB 2: Análisis de Churn
        with tab2:
            st.subheader("📊 Análisis de Churn")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribución de Churn
                fig_churn = px.pie(
                    df, 
                    names='Churn',
                    title='Distribución del Churn',
                    color='Churn',
                    color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
                )
                st.plotly_chart(fig_churn, use_container_width=True)
                
                # Churn por género
                gender_churn = pd.crosstab(df['gender'], df['Churn'], normalize='index') * 100
                fig_gender = px.bar(
                    gender_churn,
                    barmode='group',
                    title='Tasa de Churn por Género',
                    labels={'value': 'Porcentaje (%)', 'gender': 'Género'},
                    color_discrete_sequence=['#2ecc71', '#e74c3c']
                )
                st.plotly_chart(fig_gender, use_container_width=True)
            
            with col2:
                # Churn por tipo de contrato
                contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
                fig_contract = px.bar(
                    contract_churn,
                    barmode='group',
                    title='Tasa de Churn por Tipo de Contrato',
                    labels={'value': 'Porcentaje (%)', 'Contract': 'Contrato'},
                    color_discrete_sequence=['#2ecc71', '#e74c3c']
                )
                st.plotly_chart(fig_contract, use_container_width=True)
                
                # Churn por método de pago
                payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index') * 100
                fig_payment = px.bar(
                    payment_churn,
                    barmode='group',
                    title='Tasa de Churn por Método de Pago',
                    labels={'value': 'Porcentaje (%)', 'PaymentMethod': 'Método de Pago'},
                    color_discrete_sequence=['#2ecc71', '#e74c3c']
                )
                st.plotly_chart(fig_payment, use_container_width=True)
            
            # Análisis de Tenure (meses de permanencia)
            st.subheader("📅 Análisis de Permanencia (Tenure)")
            fig_tenure = px.box(
                df,
                x='Churn',
                y='tenure',
                color='Churn',
                title='Distribución de Tenure por Churn',
                labels={'tenure': 'Meses de Permanencia', 'Churn': 'Estado'},
                color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
            )
            st.plotly_chart(fig_tenure, use_container_width=True)
        
        # TAB 3: Análisis de Servicios
        with tab3:
            st.subheader("💼 Análisis de Servicios Contratados")
            
            servicios = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
            
            col1, col2 = st.columns(2)
            
            for idx, servicio in enumerate(servicios):
                if servicio in df.columns:
                    service_churn = pd.crosstab(df[servicio], df['Churn'], normalize='index') * 100
                    
                    fig = px.bar(
                        service_churn,
                        barmode='group',
                        title=f'Churn - {servicio}',
                        labels={'value': 'Porcentaje (%)', servicio: 'Servicio'},
                        color_discrete_sequence=['#2ecc71', '#e74c3c']
                    )
                    
                    if idx % 2 == 0:
                        with col1:
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        with col2:
                            st.plotly_chart(fig, use_container_width=True)
        
        # TAB 4: Análisis Financiero
        with tab4:
            st.subheader("💰 Análisis Financiero")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Cargos mensuales
                fig_monthly = px.box(
                    df,
                    x='Churn',
                    y='MonthlyCharges',
                    color='Churn',
                    title='Cargos Mensuales por Estado de Churn',
                    labels={'MonthlyCharges': 'Cargos Mensuales ($)', 'Churn': 'Estado'},
                    color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
                )
                st.plotly_chart(fig_monthly, use_container_width=True)
                
                # Histograma de cargos mensuales
                fig_hist_monthly = px.histogram(
                    df,
                    x='MonthlyCharges',
                    color='Churn',
                    nbins=30,
                    title='Distribución de Cargos Mensuales',
                    labels={'MonthlyCharges': 'Cargos Mensuales ($)'},
                    color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
                )
                st.plotly_chart(fig_hist_monthly, use_container_width=True)
            
            with col2:
                # Cargos totales
                if 'TotalCharges' in df.columns:
                    # Convertir a numérico
                    df_temp = df.copy()
                    df_temp['TotalCharges'] = pd.to_numeric(df_temp['TotalCharges'], errors='coerce')
                    df_temp = df_temp.dropna(subset=['TotalCharges'])
                    
                    fig_total = px.box(
                        df_temp,
                        x='Churn',
                        y='TotalCharges',
                        color='Churn',
                        title='Cargos Totales por Estado de Churn',
                        labels={'TotalCharges': 'Cargos Totales ($)', 'Churn': 'Estado'},
                        color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
                    )
                    st.plotly_chart(fig_total, use_container_width=True)
                    
                    # Scatter plot: Tenure vs Total Charges
                    fig_scatter = px.scatter(
                        df_temp,
                        x='tenure',
                        y='TotalCharges',
                        color='Churn',
                        title='Relación entre Tenure y Cargos Totales',
                        labels={'tenure': 'Meses de Permanencia', 'TotalCharges': 'Cargos Totales ($)'},
                        color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'}
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)

# ============================================================================
# PÁGINA: MODELO ML
# ============================================================================
elif pagina == "🤖 Modelo ML":
    st.markdown('<div class="sub-header">🤖 Rendimiento del Modelo</div>', 
                unsafe_allow_html=True)
    
    modelo, encoders, scaler, info = cargar_modelo()
    
    if info is not None:
        # Métricas principales
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Modelo", info['nombre_modelo'])
        with col2:
            st.metric("Accuracy", f"{info['accuracy']:.4f}")
        with col3:
            st.metric("Precision", f"{info['precision']:.4f}")
        with col4:
            st.metric("Recall", f"{info['recall']:.4f}")
        with col5:
            st.metric("ROC-AUC", f"{info['roc_auc']:.4f}")
        
        st.info("""
        📌 **Nota importante sobre las métricas:**
        - **Recall** es crucial en problemas de Churn (detectar clientes en riesgo)
        - **Precision** ayuda a evitar falsos positivos (recursos desperdiciados)
        - **ROC-AUC** mide la capacidad general del modelo
        """)
        
        # Mostrar gráficos
        st.subheader("📊 Visualizaciones del Modelo")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Comparación", "Matriz de Confusión", "Curva ROC", "Precision-Recall", "Importancia"]
        )
        
        with tab1:
            try:
                img = Image.open('comparacion_modelos.png')
                st.image(img, caption='Comparación de Modelos', use_container_width=True)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
        
        with tab2:
            try:
                img = Image.open('matriz_confusion.png')
                st.image(img, caption='Matriz de Confusión', use_container_width=True)
                
                st.info("""
                **Interpretación de la Matriz de Confusión:**
                - **Verdaderos Negativos (TN)**: Clientes que NO abandonan correctamente predichos
                - **Falsos Positivos (FP)**: Clientes activos predichos como churn
                - **Falsos Negativos (FN)**: Clientes que abandonan NO detectados ❌ (¡Crítico!)
                - **Verdaderos Positivos (TP)**: Clientes en riesgo correctamente identificados ✅
                """)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
        
        with tab3:
            try:
                img = Image.open('curva_roc.png')
                st.image(img, caption='Curva ROC', use_container_width=True)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
        
        with tab4:
            try:
                img = Image.open('curva_precision_recall.png')
                st.image(img, caption='Curva Precision-Recall', use_container_width=True)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
        
        with tab5:
            try:
                img = Image.open('importancia_caracteristicas.png')
                st.image(img, caption='Importancia de Características', use_container_width=True)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
    
    else:
        st.warning("⚠️ Primero debes ejecutar 'modelo_ml.py' para entrenar el modelo")

# ============================================================================
# PÁGINA: PREDICCIÓN
# ============================================================================
elif pagina == "🔮 Predicción de Churn":
    st.markdown('<div class="sub-header">🔮 Predicción de Churn del Cliente</div>', 
                unsafe_allow_html=True)
    
    modelo, encoders, scaler, info = cargar_modelo()
    df = cargar_datos()
    
    if modelo is not None and df is not None:
        st.write("""
        Ingresa los datos del cliente para predecir la probabilidad de **Churn** (abandono).
        """)
        
        # Crear formulario en tres columnas
        with st.form("prediction_form"):
            st.subheader("👤 Información del Cliente")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Demografía**")
                gender = st.selectbox("Género", ['Male', 'Female'])
                senior_citizen = st.selectbox("Ciudadano Mayor", ['No', 'Yes'])
                partner = st.selectbox("Tiene Pareja", ['No', 'Yes'])
                dependents = st.selectbox("Tiene Dependientes", ['No', 'Yes'])
            
            with col2:
                st.markdown("**Servicios de Teléfono**")
                phone_service = st.selectbox("Servicio Telefónico", ['No', 'Yes'])
                multiple_lines = st.selectbox("Múltiples Líneas", ['No', 'Yes', 'No phone service'])
                
                st.markdown("**Internet**")
                internet_service = st.selectbox("Servicio de Internet", ['DSL', 'Fiber optic', 'No'])
                online_security = st.selectbox("Seguridad Online", ['No', 'Yes', 'No internet service'])
                online_backup = st.selectbox("Backup Online", ['No', 'Yes', 'No internet service'])
            
            with col3:
                st.markdown("**Servicios Adicionales**")
                device_protection = st.selectbox("Protección de Dispositivo", ['No', 'Yes', 'No internet service'])
                tech_support = st.selectbox("Soporte Técnico", ['No', 'Yes', 'No internet service'])
                streaming_tv = st.selectbox("Streaming TV", ['No', 'Yes', 'No internet service'])
                streaming_movies = st.selectbox("Streaming Películas", ['No', 'Yes', 'No internet service'])
            
            st.markdown("---")
            st.subheader("💳 Información de la Cuenta")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                tenure = st.number_input("Meses de Permanencia", min_value=0, max_value=100, value=12)
                contract = st.selectbox("Tipo de Contrato", ['Month-to-month', 'One year', 'Two year'])
            
            with col2:
                paperless_billing = st.selectbox("Facturación Electrónica", ['No', 'Yes'])
                payment_method = st.selectbox("Método de Pago", 
                                             ['Electronic check', 'Mailed check', 
                                              'Bank transfer (automatic)', 'Credit card (automatic)'])
            
            with col3:
                monthly_charges = st.number_input("Cargos Mensuales ($)", 
                                                 min_value=0.0, max_value=200.0, value=50.0, step=0.1)
                total_charges = st.number_input("Cargos Totales ($)", 
                                               min_value=0.0, max_value=10000.0, 
                                               value=float(monthly_charges * tenure), step=0.1)
            
            submit = st.form_submit_button("🔮 Predecir Churn", use_container_width=True)
        
        if submit:
            # Crear dataframe con los datos
            # Convertir SeniorCitizen a formato correcto
            senior_citizen_val = 1 if senior_citizen == 'Yes' else 0
            
            datos_entrada = pd.DataFrame({
                'gender': [gender],
                'SeniorCitizen': [senior_citizen_val],
                'Partner': [partner],
                'Dependents': [dependents],
                'tenure': [tenure],
                'PhoneService': [phone_service],
                'MultipleLines': [multiple_lines],
                'InternetService': [internet_service],
                'OnlineSecurity': [online_security],
                'OnlineBackup': [online_backup],
                'DeviceProtection': [device_protection],
                'TechSupport': [tech_support],
                'StreamingTV': [streaming_tv],
                'StreamingMovies': [streaming_movies],
                'Contract': [contract],
                'PaperlessBilling': [paperless_billing],
                'PaymentMethod': [payment_method],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [total_charges]
            })
            
            # Preprocesar datos
            datos_procesados = datos_entrada.copy()
            
            # Codificar variables categóricas
            for col in info['categorical_cols']:
                if col in encoders and col in datos_procesados.columns:
                    try:
                        datos_procesados[col] = encoders[col].transform(datos_entrada[col].astype(str))
                    except:
                        # Si hay un valor nuevo, usar el más común
                        datos_procesados[col] = 0
            
            # Asegurar que todas las columnas estén presentes
            for col in info['feature_names']:
                if col not in datos_procesados.columns:
                    datos_procesados[col] = 0
            
            # Reordenar columnas según el modelo
            datos_procesados = datos_procesados[info['feature_names']]
            
            # Escalar variables numéricas
            datos_procesados[info['numerical_cols']] = scaler.transform(
                datos_procesados[info['numerical_cols']]
            )
            
            # Realizar predicción
            prediccion = modelo.predict(datos_procesados)[0]
            probabilidad = modelo.predict_proba(datos_procesados)[0]
            
            # Mostrar resultado
            st.markdown("---")
            st.subheader("📊 Resultado de la Predicción")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                if prediccion == 1:
                    st.error("⚠️ ALTO RIESGO DE CHURN")
                    st.markdown("""
                    **Acciones Recomendadas:**
                    - 🎁 Ofrecer promociones especiales
                    - 📞 Contacto proactivo del área de retención
                    - 💡 Proponer mejora de plan/servicios
                    - 🤝 Revisar satisfacción del cliente
                    """)
                else:
                    st.success("✅ BAJO RIESGO DE CHURN")
                    st.markdown("""
                    **Acciones Recomendadas:**
                    - 😊 Mantener calidad de servicio
                    - 📧 Comunicación regular de valor
                    - 🎯 Oportunidades de upselling
                    - ⭐ Programas de fidelización
                    """)
            
            with col2:
                # Crear gráfico de gauge para probabilidad de churn
                prob_churn = probabilidad[1] * 100
                
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = prob_churn,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Probabilidad de Churn", 'font': {'size': 20}},
                    delta = {'reference': 50, 'increasing': {'color': "red"}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': '#2ecc71'},
                            {'range': [30, 70], 'color': '#f39c12'},
                            {'range': [70, 100], 'color': '#e74c3c'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            # Métricas detalladas
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Probabilidad NO Churn", f"{probabilidad[0]*100:.2f}%")
            with col2:
                st.metric("Probabilidad Churn", f"{probabilidad[1]*100:.2f}%")
            with col3:
                risk_level = "ALTO" if prob_churn > 70 else ("MEDIO" if prob_churn > 30 else "BAJO")
                st.metric("Nivel de Riesgo", risk_level)
            
            # Gráfico de barras de probabilidades
            fig = go.Figure(data=[
                go.Bar(
                    x=['No Churn', 'Churn'],
                    y=[probabilidad[0]*100, probabilidad[1]*100],
                    marker_color=['#2ecc71', '#e74c3c'],
                    text=[f"{probabilidad[0]*100:.2f}%", f"{probabilidad[1]*100:.2f}%"],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title='Distribución de Probabilidades',
                yaxis_title='Probabilidad (%)',
                showlegend=False,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.warning("⚠️ Primero debes ejecutar 'modelo_ml.py' para entrenar el modelo")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #7f8c8d; padding: 2rem;'>
    <p>📞 Telco Customer Churn Analysis Dashboard</p>
    <p>Desarrollado con Streamlit y Machine Learning</p>
    <p>Predicción en tiempo real para retención de clientes</p>
</div>
""", unsafe_allow_html=True)
