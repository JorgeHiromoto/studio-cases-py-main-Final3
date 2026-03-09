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
    page_title="Bank Marketing Analysis",
    page_icon="🏦",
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
        background: linear-gradient(90deg, #3498db, #2ecc71);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495e;
        padding: 0.5rem;
        border-left: 5px solid #3498db;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #3498db;
    }
    </style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="main-header">🏦 Bank Marketing - Análisis y Predicción</h1>', 
            unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Navegación")
pagina = st.sidebar.radio(
    "Selecciona una sección:",
    ["🏠 Inicio", "📈 Análisis Exploratorio", "🤖 Modelo ML", "🔮 Predicción"]
)

# Función para cargar datos
@st.cache_data
def cargar_datos():
    try:
        df = pd.read_csv('BankMarketing.csv', delimiter=';')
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
        st.warning(f"Modelos no encontrados. Ejecuta primero 'modelo_ml.py'")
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
        Este proyecto analiza datos de campañas de marketing de un banco portugués 
        para predecir si un cliente suscribirá un depósito a plazo.
        
        ### 📊 Dataset
        El dataset contiene información sobre:
        - **Información del Cliente**: edad, trabajo, educación, estado civil
        - **Información Financiera**: saldo, préstamos, créditos
        - **Contacto de Campaña**: tipo de contacto, mes, día, duración
        - **Indicadores Económicos**: tasa de empleo, índice de precios, euribor
        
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
        
        1. Explora los datos en la sección de Análisis
        2. Revisa el rendimiento del modelo ML
        3. Realiza predicciones con nuevos datos
        """)
        
        # Mostrar estadísticas básicas
        df = cargar_datos()
        if df is not None:
            st.metric("Total de Registros", f"{len(df):,}")
            st.metric("Características", f"{len(df.columns)}")
            
            tasa_conversion = (df['y'] == 'yes').sum() / len(df) * 100
            st.metric("Tasa de Conversión", f"{tasa_conversion:.2f}%")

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
            ["📋 Vista General", "📊 Distribuciones", "🔍 Correlaciones", "📈 Gráficos Avanzados"]
        )
        
        # TAB 1: Vista General
        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Filas", f"{df.shape[0]:,}")
            with col2:
                st.metric("Columnas", f"{df.shape[1]}")
            with col3:
                conversion_si = (df['y'] == 'yes').sum()
                st.metric("Conversiones (Sí)", f"{conversion_si:,}")
            with col4:
                conversion_no = (df['y'] == 'no').sum()
                st.metric("No Conversiones", f"{conversion_no:,}")
            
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
        
        # TAB 2: Distribuciones
        with tab2:
            st.subheader("📊 Distribución de Variables")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribución de la variable objetivo
                fig_target = px.pie(
                    df, 
                    names='y', 
                    title='Distribución de la Variable Objetivo',
                    color_discrete_sequence=['#e74c3c', '#2ecc71']
                )
                st.plotly_chart(fig_target, use_container_width=True)
                
                # Distribución de edad
                fig_age = px.histogram(
                    df, 
                    x='age', 
                    nbins=30,
                    title='Distribución de Edad',
                    labels={'age': 'Edad'},
                    color_discrete_sequence=['#3498db']
                )
                st.plotly_chart(fig_age, use_container_width=True)
            
            with col2:
                # Distribución por trabajo
                job_counts = df['job'].value_counts().head(10)
                fig_job = px.bar(
                    x=job_counts.values,
                    y=job_counts.index,
                    orientation='h',
                    title='Top 10 Ocupaciones',
                    labels={'x': 'Frecuencia', 'y': 'Ocupación'},
                    color_discrete_sequence=['#9b59b6']
                )
                st.plotly_chart(fig_job, use_container_width=True)
                
                # Distribución por educación
                edu_counts = df['education'].value_counts()
                fig_edu = px.bar(
                    x=edu_counts.index,
                    y=edu_counts.values,
                    title='Distribución por Nivel Educativo',
                    labels={'x': 'Educación', 'y': 'Frecuencia'},
                    color_discrete_sequence=['#f39c12']
                )
                st.plotly_chart(fig_edu, use_container_width=True)
        
        # TAB 3: Correlaciones
        with tab3:
            st.subheader("🔍 Análisis de Correlación")
            
            # Seleccionar solo columnas numéricas
            numeric_df = df.select_dtypes(include=[np.number])
            
            # Calcular correlación
            corr_matrix = numeric_df.corr()
            
            # Crear heatmap con plotly
            fig_corr = px.imshow(
                corr_matrix,
                text_auto='.2f',
                aspect='auto',
                color_continuous_scale='RdBu_r',
                title='Mapa de Calor - Correlación entre Variables Numéricas'
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Mostrar correlaciones más fuertes
            st.subheader("🔝 Correlaciones Más Fuertes")
            
            # Crear lista de correlaciones
            corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_pairs.append({
                        'Variable 1': corr_matrix.columns[i],
                        'Variable 2': corr_matrix.columns[j],
                        'Correlación': corr_matrix.iloc[i, j]
                    })
            
            corr_df = pd.DataFrame(corr_pairs)
            corr_df = corr_df.reindex(corr_df['Correlación'].abs().sort_values(ascending=False).index)
            st.dataframe(corr_df.head(10), use_container_width=True)
        
        # TAB 4: Gráficos Avanzados
        with tab4:
            st.subheader("📈 Análisis Avanzado")
            
            # Conversión por edad
            edad_conversion = df.groupby('age')['y'].apply(
                lambda x: (x == 'yes').sum() / len(x) * 100
            ).reset_index()
            edad_conversion.columns = ['Edad', 'Tasa de Conversión (%)']
            
            fig_edad_conv = px.line(
                edad_conversion,
                x='Edad',
                y='Tasa de Conversión (%)',
                title='Tasa de Conversión por Edad',
                markers=True
            )
            st.plotly_chart(fig_edad_conv, use_container_width=True)
            
            # Conversión por mes
            mes_conversion = df.groupby('month').agg({
                'y': lambda x: (x == 'yes').sum() / len(x) * 100
            }).reset_index()
            mes_conversion.columns = ['Mes', 'Tasa de Conversión (%)']
            
            fig_mes = px.bar(
                mes_conversion,
                x='Mes',
                y='Tasa de Conversión (%)',
                title='Tasa de Conversión por Mes',
                color='Tasa de Conversión (%)',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig_mes, use_container_width=True)

# ============================================================================
# PÁGINA: MODELO ML
# ============================================================================
elif pagina == "🤖 Modelo ML":
    st.markdown('<div class="sub-header">🤖 Rendimiento del Modelo</div>', 
                unsafe_allow_html=True)
    
    modelo, encoders, scaler, info = cargar_modelo()
    
    if info is not None:
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Modelo", info['nombre_modelo'])
        with col2:
            st.metric("Accuracy", f"{info['accuracy']:.4f}")
        with col3:
            st.metric("F1-Score", f"{info['f1_score']:.4f}")
        with col4:
            st.metric("ROC-AUC", f"{info['roc_auc']:.4f}")
        
        # Mostrar gráficos
        st.subheader("📊 Visualizaciones del Modelo")
        
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Comparación", "Matriz de Confusión", "Curva ROC", "Importancia"]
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
                img = Image.open('importancia_caracteristicas.png')
                st.image(img, caption='Importancia de Características', use_container_width=True)
            except:
                st.warning("Ejecuta primero 'modelo_ml.py' para generar las visualizaciones")
    
    else:
        st.warning("⚠️ Primero debes ejecutar 'modelo_ml.py' para entrenar el modelo")

# ============================================================================
# PÁGINA: PREDICCIÓN
# ============================================================================
elif pagina == "🔮 Predicción":
    st.markdown('<div class="sub-header">🔮 Realizar Predicción</div>', 
                unsafe_allow_html=True)
    
    modelo, encoders, scaler, info = cargar_modelo()
    df = cargar_datos()
    
    if modelo is not None and df is not None:
        st.write("""
        Ingresa los datos del cliente para predecir si suscribirá un depósito a plazo.
        """)
        
        # Crear formulario
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Edad", min_value=18, max_value=100, value=35)
                job = st.selectbox("Trabajo", df['job'].unique())
                marital = st.selectbox("Estado Civil", df['marital'].unique())
                education = st.selectbox("Educación", df['education'].unique())
                default = st.selectbox("Crédito en Default", df['default'].unique())
                housing = st.selectbox("Préstamo Hipotecario", df['housing'].unique())
                loan = st.selectbox("Préstamo Personal", df['loan'].unique())
            
            with col2:
                contact = st.selectbox("Tipo de Contacto", df['contact'].unique())
                month = st.selectbox("Mes", df['month'].unique())
                day_of_week = st.selectbox("Día de la Semana", df['day_of_week'].unique())
                duration = st.number_input("Duración (seg)", min_value=0, max_value=5000, value=200)
                campaign = st.number_input("Contactos en Campaña", min_value=1, max_value=50, value=2)
                pdays = st.number_input("Días desde último contacto", min_value=0, max_value=999, value=999)
                previous = st.number_input("Contactos Previos", min_value=0, max_value=10, value=0)
            
            with col3:
                poutcome = st.selectbox("Resultado Previo", df['poutcome'].unique())
                emp_var_rate = st.number_input("Tasa Variación Empleo", 
                                              min_value=-5.0, max_value=5.0, value=1.1, step=0.1)
                cons_price_idx = st.number_input("Índice Precios Consumo", 
                                                min_value=90.0, max_value=100.0, value=93.994, step=0.001)
                cons_conf_idx = st.number_input("Índice Confianza Consumidor", 
                                               min_value=-50.0, max_value=0.0, value=-36.4, step=0.1)
                euribor3m = st.number_input("Euribor 3m", 
                                           min_value=0.0, max_value=10.0, value=4.857, step=0.001)
                nr_employed = st.number_input("Nº Empleados", 
                                             min_value=4000.0, max_value=6000.0, value=5191.0, step=1.0)
            
            submit = st.form_submit_button("🔮 Predecir", use_container_width=True)
        
        if submit:
            # Crear dataframe con los datos
            datos_entrada = pd.DataFrame({
                'age': [age],
                'job': [job],
                'marital': [marital],
                'education': [education],
                'default': [default],
                'housing': [housing],
                'loan': [loan],
                'contact': [contact],
                'month': [month],
                'day_of_week': [day_of_week],
                'duration': [duration],
                'campaign': [campaign],
                'pdays': [pdays],
                'previous': [previous],
                'poutcome': [poutcome],
                'emp.var.rate': [emp_var_rate],
                'cons.price.idx': [cons_price_idx],
                'cons.conf.idx': [cons_conf_idx],
                'euribor3m': [euribor3m],
                'nr.employed': [nr_employed]
            })
            
            # Preprocesar datos
            datos_procesados = datos_entrada.copy()
            
            # Codificar variables categóricas
            for col in info['categorical_cols']:
                if col in encoders:
                    datos_procesados[col] = encoders[col].transform(datos_entrada[col].astype(str))
            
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
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediccion == 1:
                    st.success("✅ EL CLIENTE PROBABLEMENTE SUSCRIBIRÁ")
                    st.balloons()
                else:
                    st.error("❌ EL CLIENTE PROBABLEMENTE NO SUSCRIBIRÁ")
            
            with col2:
                st.metric("Probabilidad de NO", f"{probabilidad[0]*100:.2f}%")
                st.metric("Probabilidad de SÍ", f"{probabilidad[1]*100:.2f}%")
            
            # Gráfico de probabilidades
            fig = go.Figure(data=[
                go.Bar(
                    x=['No Suscribirá', 'Sí Suscribirá'],
                    y=[probabilidad[0]*100, probabilidad[1]*100],
                    marker_color=['#e74c3c', '#2ecc71'],
                    text=[f"{probabilidad[0]*100:.2f}%", f"{probabilidad[1]*100:.2f}%"],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title='Probabilidades de Predicción',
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
    <p>🏦 Bank Marketing Analysis Dashboard</p>
    <p>Desarrollado con Streamlit y Machine Learning</p>
</div>
""", unsafe_allow_html=True)
