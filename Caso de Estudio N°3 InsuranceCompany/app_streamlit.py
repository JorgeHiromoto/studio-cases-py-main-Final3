"""
Aplicación Streamlit - Insurance Company
Predicción de Renovación de Pólizas de Seguros
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os

# Configuración de la página
st.set_page_config(
    page_title="Insurance Company - Renovación de Pólizas",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2c3e50;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495e;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def cargar_datos():
    """Carga el dataset"""
    return pd.read_csv('InsuranceCompany.csv')

@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado y objetos relacionados"""
    modelo = joblib.load('mejor_modelo.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    scaler = joblib.load('scaler.pkl')
    info_modelo = joblib.load('info_modelo.pkl')
    return modelo, label_encoders, scaler, info_modelo

def pagina_inicio():
    """Página de inicio"""
    st.markdown('<h1 class="main-header">🏥 Insurance Company - Predicción de Renovación</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div style='background-color: #e8f4f8; padding: 2rem; border-radius: 1rem; border: 2px solid #3498db;'>
            <h2 style='color: #2c3e50; text-align: center;'>Sistema de Predicción de Renovación de Pólizas</h2>
            <p style='font-size: 1.1rem; text-align: justify; color: #34495e;'>
                Este sistema utiliza <strong>Machine Learning</strong> para predecir la probabilidad de que un cliente 
                renueve su póliza de seguros. El modelo ha sido entrenado con datos históricos de más de 79,000 clientes 
                y considera múltiples factores como:
            </p>
            <ul style='font-size: 1rem; color: #34495e;'>
                <li>📊 Historial de pagos y primas pagadas</li>
                <li>💰 Nivel de ingresos del cliente</li>
                <li>📍 Tipo de residencia y canal de sourcing</li>
                <li>⏰ Comportamiento de pagos atrasados</li>
                <li>🎯 Score de suscripción</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Cargar datos para estadísticas
    df = cargar_datos()
    
    st.markdown('<h2 class="sub-header">📊 Estadísticas del Dataset</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📋 Total de Registros",
            value=f"{len(df):,}",
            delta="Dataset completo"
        )
    
    with col2:
        tasa_renovacion = (df['renewal'].sum() / len(df)) * 100
        st.metric(
            label="✅ Tasa de Renovación",
            value=f"{tasa_renovacion:.2f}%",
            delta=f"{df['renewal'].sum():,} clientes"
        )
    
    with col3:
        edad_promedio = (df['age_in_days'] / 365.25).mean()
        st.metric(
            label="👤 Edad Promedio",
            value=f"{edad_promedio:.1f} años",
            delta="Promedio general"
        )
    
    with col4:
        ingreso_promedio = df['Income'].mean()
        st.metric(
            label="💵 Ingreso Promedio",
            value=f"${ingreso_promedio:,.0f}",
            delta="Por cliente"
        )
    
    st.markdown("---")
    
    st.markdown('<h2 class="sub-header">🚀 Funcionalidades</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Análisis Exploratorio</h3>
            <p>Visualizaciones completas del dataset con 10 gráficos diferentes que muestran patrones y tendencias.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 Modelo ML</h3>
            <p>Información detallada del modelo de Machine Learning, métricas de rendimiento y comparación de algoritmos.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Predicción</h3>
            <p>Realiza predicciones individuales ingresando los datos del cliente y obtén probabilidades en tiempo real.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.info("👈 Usa el menú lateral para navegar entre las diferentes secciones")

def pagina_analisis_exploratorio():
    """Página de análisis exploratorio"""
    st.markdown('<h1 class="main-header">📊 Análisis Exploratorio de Datos</h1>', unsafe_allow_html=True)
    
    df = cargar_datos()
    
    # Tabs para organizar el contenido
    tab1, tab2, tab3 = st.tabs(["📈 Visualizaciones", "📋 Datos", "📊 Estadísticas"])
    
    with tab1:
        st.markdown('<h2 class="sub-header">Visualizaciones del Dataset</h2>', unsafe_allow_html=True)
        
        # Lista de imágenes
        imagenes = [
            ('01_distribucion_renovacion.png', 'Distribución de Renovación'),
            ('02_distribucion_edad.png', 'Distribución de Edad'),
            ('03_analisis_ingresos.png', 'Análisis de Ingresos'),
            ('04_analisis_primas.png', 'Análisis de Primas'),
            ('05_analisis_pagos_atrasados.png', 'Análisis de Pagos Atrasados'),
            ('06_analisis_canales.png', 'Análisis de Canales'),
            ('07_analisis_residencia.png', 'Análisis de Tipo de Residencia'),
            ('08_matriz_correlacion.png', 'Matriz de Correlación'),
            ('09_analisis_score.png', 'Análisis de Score de Suscripción'),
            ('10_analisis_primas_pagadas.png', 'Análisis de Primas Pagadas')
        ]
        
        # Mostrar imágenes en grid 2x5
        for i in range(0, len(imagenes), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                if os.path.exists(imagenes[i][0]):
                    st.subheader(imagenes[i][1])
                    imagen = Image.open(imagenes[i][0])
                    st.image(imagen, use_container_width=True)
                else:
                    st.warning(f"⚠️ {imagenes[i][0]} no encontrada. Ejecuta primero analisis_exploratorio.py")
            
            with col2:
                if i + 1 < len(imagenes):
                    if os.path.exists(imagenes[i+1][0]):
                        st.subheader(imagenes[i+1][1])
                        imagen = Image.open(imagenes[i+1][0])
                        st.image(imagen, use_container_width=True)
                    else:
                        st.warning(f"⚠️ {imagenes[i+1][0]} no encontrada. Ejecuta primero analisis_exploratorio.py")
    
    with tab2:
        st.markdown('<h2 class="sub-header">Exploración de Datos</h2>', unsafe_allow_html=True)
        
        # Mostrar primeras filas
        st.subheader("🔍 Primeras 10 filas del dataset")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Información del dataset
        st.subheader("📋 Información del Dataset")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dimensiones:**")
            st.write(f"- Filas: {df.shape[0]:,}")
            st.write(f"- Columnas: {df.shape[1]}")
            
            st.write("**Valores Nulos:**")
            nulos = df.isnull().sum()
            if nulos.sum() > 0:
                st.write(nulos[nulos > 0])
            else:
                st.success("✅ No hay valores nulos")
        
        with col2:
            st.write("**Tipos de Datos:**")
            st.write(df.dtypes)
    
    with tab3:
        st.markdown('<h2 class="sub-header">Estadísticas Descriptivas</h2>', unsafe_allow_html=True)
        
        # Estadísticas generales
        st.subheader("📊 Estadísticas de Variables Numéricas")
        st.dataframe(df.describe(), use_container_width=True)
        
        # Análisis de variable objetivo
        st.subheader("🎯 Análisis de Variable Objetivo: Renovación")
        
        col1, col2 = st.columns(2)
        
        with col1:
            renewal_counts = df['renewal'].value_counts()
            fig = go.Figure(data=[
                go.Bar(
                    x=['No Renueva', 'Sí Renueva'],
                    y=renewal_counts.values,
                    marker_color=['#e74c3c', '#2ecc71'],
                    text=renewal_counts.values,
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="Distribución de Renovación",
                xaxis_title="Estado",
                yaxis_title="Cantidad",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = go.Figure(data=[
                go.Pie(
                    labels=['No Renueva', 'Sí Renueva'],
                    values=renewal_counts.values,
                    marker_colors=['#e74c3c', '#2ecc71'],
                    hole=0.4
                )
            ])
            fig.update_layout(
                title="Proporción de Renovación",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

def pagina_modelo_ml():
    """Página del modelo ML"""
    st.markdown('<h1 class="main-header">🤖 Modelo de Machine Learning</h1>', unsafe_allow_html=True)
    
    try:
        modelo, label_encoders, scaler, info_modelo = cargar_modelo()
        
        # Información del modelo
        st.markdown('<h2 class="sub-header">📋 Información del Modelo</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Modelo Seleccionado</h3>
                <p style='font-size: 1.5rem; font-weight: bold; color: #3498db;'>{info_modelo['nombre_modelo']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total de Features</h3>
                <p style='font-size: 1.5rem; font-weight: bold; color: #9b59b6;'>{len(info_modelo['feature_names'])}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            roc_auc = info_modelo['metricas']['roc_auc']
            st.markdown(f"""
            <div class="metric-card">
                <h3>ROC-AUC Score</h3>
                <p style='font-size: 1.5rem; font-weight: bold; color: #2ecc71;'>{roc_auc:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Métricas del modelo
        st.markdown('<h2 class="sub-header">📊 Métricas de Rendimiento</h2>', unsafe_allow_html=True)
        
        metricas = info_modelo['metricas']
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                label="Accuracy",
                value=f"{metricas['accuracy']:.4f}",
                delta=f"{metricas['accuracy']*100:.2f}%"
            )
        
        with col2:
            st.metric(
                label="Precision",
                value=f"{metricas['precision']:.4f}",
                delta=f"{metricas['precision']*100:.2f}%"
            )
        
        with col3:
            st.metric(
                label="Recall",
                value=f"{metricas['recall']:.4f}",
                delta=f"{metricas['recall']*100:.2f}%"
            )
        
        with col4:
            st.metric(
                label="F1-Score",
                value=f"{metricas['f1_score']:.4f}",
                delta=f"{metricas['f1_score']*100:.2f}%"
            )
        
        with col5:
            st.metric(
                label="ROC-AUC",
                value=f"{metricas['roc_auc']:.4f}",
                delta=f"{metricas['roc_auc']*100:.2f}%"
            )
        
        # Gráfico de métricas
        fig = go.Figure(data=[
            go.Bar(
                x=list(metricas.keys()),
                y=list(metricas.values()),
                marker_color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'],
                text=[f"{v:.4f}" for v in metricas.values()],
                textposition='auto',
            )
        ])
        fig.update_layout(
            title=f"Métricas de Rendimiento - {info_modelo['nombre_modelo']}",
            xaxis_title="Métrica",
            yaxis_title="Score",
            yaxis_range=[0, 1],
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Visualizaciones del modelo
        st.markdown('<h2 class="sub-header">📈 Visualizaciones del Modelo</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists('comparacion_modelos.png'):
                st.subheader("Comparación de Modelos")
                imagen = Image.open('comparacion_modelos.png')
                st.image(imagen, use_container_width=True)
            else:
                st.warning("⚠️ comparacion_modelos.png no encontrada. Ejecuta primero modelo_ml.py")
        
        with col2:
            if os.path.exists('matriz_confusion_mejor_modelo.png'):
                st.subheader("Matriz de Confusión")
                imagen = Image.open('matriz_confusion_mejor_modelo.png')
                st.image(imagen, use_container_width=True)
            else:
                st.warning("⚠️ matriz_confusion_mejor_modelo.png no encontrada. Ejecuta primero modelo_ml.py")
        
        # Importancia de features
        if os.path.exists('importancia_features.png'):
            st.subheader("Importancia de Features")
            imagen = Image.open('importancia_features.png')
            st.image(imagen, use_container_width=True)
        
        # Features utilizadas
        st.markdown('<h2 class="sub-header">🔍 Features Utilizadas</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Features Numéricas:**")
            features_numericas = [f for f in info_modelo['feature_names'] if f not in ['sourcing_channel', 'residence_area_type']]
            for i, feat in enumerate(features_numericas, 1):
                st.write(f"{i}. {feat}")
        
        with col2:
            st.write("**Features Categóricas:**")
            features_categoricas = [f for f in info_modelo['feature_names'] if f in ['sourcing_channel', 'residence_area_type']]
            for i, feat in enumerate(features_categoricas, 1):
                st.write(f"{i}. {feat}")
        
    except FileNotFoundError:
        st.error("❌ Modelo no encontrado. Por favor, ejecuta primero 'modelo_ml.py' para entrenar el modelo.")
        st.info("💡 Ejecuta el script desde la terminal: `python modelo_ml.py`")

def pagina_prediccion():
    """Página de predicción"""
    st.markdown('<h1 class="main-header">🎯 Predicción de Renovación</h1>', unsafe_allow_html=True)
    
    try:
        modelo, label_encoders, scaler, info_modelo = cargar_modelo()
        df = cargar_datos()
        
        st.markdown("""
        <div class="warning-box">
            <h3>📝 Instrucciones</h3>
            <p>Completa todos los campos del formulario con la información del cliente para obtener una predicción de renovación.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Formulario de entrada
        st.markdown('<h2 class="sub-header">📋 Datos del Cliente</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Información Personal")
            
            age_in_years = st.number_input(
                "Edad (años)",
                min_value=18,
                max_value=100,
                value=35,
                step=1,
                help="Edad del cliente en años"
            )
            age_in_days = int(age_in_years * 365.25)
            
            income = st.number_input(
                "Ingresos Anuales ($)",
                min_value=0,
                max_value=1000000,
                value=200000,
                step=10000,
                help="Ingresos anuales del cliente"
            )
            
            residence_area_type = st.selectbox(
                "Tipo de Residencia",
                options=['Urban', 'Rural'],
                help="Tipo de área donde reside el cliente"
            )
            
            sourcing_channel = st.selectbox(
                "Canal de Sourcing",
                options=['A', 'B', 'C', 'D', 'E'],
                help="Canal por el cual se originó el cliente"
            )
        
        with col2:
            st.subheader("Información de Póliza")
            
            premium = st.selectbox(
                "Monto de Prima",
                options=sorted(df['premium'].unique()),
                index=0,
                help="Monto de la prima del seguro"
            )
            
            no_of_premiums_paid = st.number_input(
                "Número de Primas Pagadas",
                min_value=0,
                max_value=50,
                value=5,
                step=1,
                help="Cantidad de primas que ha pagado el cliente"
            )
            
            perc_premium_paid_by_cash_credit = st.slider(
                "% Premium Pagado en Efectivo/Crédito",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
                help="Porcentaje de la prima pagada en efectivo o crédito"
            )
            
            application_underwriting_score = st.slider(
                "Score de Suscripción",
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=0.1,
                help="Score de evaluación de suscripción"
            )
        
        st.markdown('<h2 class="sub-header">📊 Historial de Pagos</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            count_3_6_months_late = st.number_input(
                "Pagos Atrasados 3-6 Meses",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=1.0,
                help="Cantidad de pagos atrasados en el período de 3-6 meses"
            )
        
        with col2:
            count_6_12_months_late = st.number_input(
                "Pagos Atrasados 6-12 Meses",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=1.0,
                help="Cantidad de pagos atrasados en el período de 6-12 meses"
            )
        
        with col3:
            count_more_than_12_months_late = st.number_input(
                "Pagos Atrasados >12 Meses",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=1.0,
                help="Cantidad de pagos atrasados de más de 12 meses"
            )
        
        st.markdown("---")
        
        # Botón de predicción
        if st.button("🔮 Realizar Predicción", type="primary", use_container_width=True):
            # Preparar datos
            input_data = pd.DataFrame({
                'perc_premium_paid_by_cash_credit': [perc_premium_paid_by_cash_credit],
                'age_in_days': [age_in_days],
                'Income': [income],
                'Count_3-6_months_late': [count_3_6_months_late],
                'Count_6-12_months_late': [count_6_12_months_late],
                'Count_more_than_12_months_late': [count_more_than_12_months_late],
                'application_underwriting_score': [application_underwriting_score],
                'no_of_premiums_paid': [no_of_premiums_paid],
                'sourcing_channel': [sourcing_channel],
                'residence_area_type': [residence_area_type],
                'premium': [premium]
            })
            
            # Codificar variables categóricas
            for col, encoder in label_encoders.items():
                if col in input_data.columns:
                    input_data[col] = encoder.transform(input_data[col].astype(str))
            
            # Asegurar orden de columnas
            input_data = input_data[info_modelo['feature_names']]
            
            # Escalar
            input_scaled = scaler.transform(input_data)
            
            # Predicción
            prediccion = modelo.predict(input_scaled)[0]
            probabilidad = modelo.predict_proba(input_scaled)[0]
            
            prob_no_renueva = probabilidad[0] * 100
            prob_si_renueva = probabilidad[1] * 100
            
            # Mostrar resultados
            st.markdown("---")
            st.markdown('<h2 class="sub-header">📊 Resultados de la Predicción</h2>', unsafe_allow_html=True)
            
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob_si_renueva,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Probabilidad de Renovación (%)", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#ffcccc'},
                        {'range': [30, 70], 'color': '#fff4cc'},
                        {'range': [70, 100], 'color': '#ccffcc'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Resultados detallados
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if prediccion == 1:
                    st.markdown("""
                    <div class="success-box">
                        <h3>✅ RENOVARÁ</h3>
                        <p style='font-size: 1.2rem;'>El cliente tiene alta probabilidad de renovar su póliza.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="danger-box">
                        <h3>❌ NO RENOVARÁ</h3>
                        <p style='font-size: 1.2rem;'>El cliente tiene baja probabilidad de renovar su póliza.</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.metric(
                    label="Probabilidad NO Renueva",
                    value=f"{prob_no_renueva:.2f}%",
                    delta=f"{prob_no_renueva - 50:.2f}% vs 50%"
                )
            
            with col3:
                st.metric(
                    label="Probabilidad SÍ Renueva",
                    value=f"{prob_si_renueva:.2f}%",
                    delta=f"{prob_si_renueva - 50:.2f}% vs 50%"
                )
            
            # Gráfico de probabilidades
            st.markdown('<h3 class="sub-header">Comparación de Probabilidades</h3>', unsafe_allow_html=True)
            
            fig = go.Figure(data=[
                go.Bar(
                    x=['No Renovará', 'Sí Renovará'],
                    y=[prob_no_renueva, prob_si_renueva],
                    marker_color=['#e74c3c', '#2ecc71'],
                    text=[f"{prob_no_renueva:.2f}%", f"{prob_si_renueva:.2f}%"],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="Probabilidades de Renovación",
                xaxis_title="Resultado",
                yaxis_title="Probabilidad (%)",
                yaxis_range=[0, 100],
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Nivel de riesgo
            st.markdown('<h3 class="sub-header">⚠️ Nivel de Riesgo</h3>', unsafe_allow_html=True)
            
            if prob_si_renueva >= 70:
                riesgo = "BAJO"
                color = "success"
                mensaje = "El cliente tiene alta probabilidad de renovar. Mantener relación actual."
            elif prob_si_renueva >= 40:
                riesgo = "MEDIO"
                color = "warning"
                mensaje = "El cliente está en zona de decisión. Considerar estrategias de retención."
            else:
                riesgo = "ALTO"
                color = "error"
                mensaje = "El cliente tiene baja probabilidad de renovar. Acción inmediata requerida."
            
            if color == "success":
                st.success(f"**Riesgo de No Renovación: {riesgo}** - {mensaje}")
            elif color == "warning":
                st.warning(f"**Riesgo de No Renovación: {riesgo}** - {mensaje}")
            else:
                st.error(f"**Riesgo de No Renovación: {riesgo}** - {mensaje}")
            
            # Recomendaciones
            st.markdown('<h3 class="sub-header">💡 Recomendaciones</h3>', unsafe_allow_html=True)
            
            if prob_si_renueva < 50:
                st.markdown("""
                - 🎯 **Contactar al cliente de inmediato** para conocer sus inquietudes
                - 💰 **Ofrecer incentivos** o descuentos en la renovación
                - 📞 **Programar una llamada** del equipo de retención
                - 🎁 **Considerar beneficios adicionales** para mejorar la propuesta de valor
                - 📊 **Revisar el historial de pagos** y ofrecer planes de pago flexibles
                """)
            else:
                st.markdown("""
                - ✅ **Enviar recordatorio** de renovación próxima
                - 📧 **Comunicación estándar** del proceso de renovación
                - 🎯 **Oportunidad de upselling** de productos complementarios
                - 💼 **Mantener la calidad del servicio** actual
                """)
    
    except FileNotFoundError:
        st.error("❌ Modelo no encontrado. Por favor, ejecuta primero 'modelo_ml.py' para entrenar el modelo.")
        st.info("💡 Ejecuta el script desde la terminal: `python modelo_ml.py`")

def main():
    """Función principal de la aplicación"""
    
    # Sidebar
    st.sidebar.title("🏥 Insurance Company")
    st.sidebar.markdown("---")
    
    # Menú de navegación
    pagina = st.sidebar.radio(
        "Navegación",
        ["🏠 Inicio", "📊 Análisis Exploratorio", "🤖 Modelo ML", "🎯 Predicción"],
        label_visibility="hidden"
    )
    
    st.sidebar.markdown("---")
    
    # Información adicional
    st.sidebar.markdown("""
    ### 📌 Acerca de
    
    Sistema de predicción de renovación de pólizas de seguros utilizando Machine Learning.
    
    **Características:**
    - 📊 Análisis exploratorio completo
    - 🤖 Modelo ML entrenado
    - 🎯 Predicciones en tiempo real
    
    **Dataset:**
    - 79,853 registros
    - 12 features
    - Algoritmos: LR, DT, RF, GB
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 Desarrollado con Streamlit y Scikit-learn")
    
    # Renderizar página seleccionada
    if pagina == "🏠 Inicio":
        pagina_inicio()
    elif pagina == "📊 Análisis Exploratorio":
        pagina_analisis_exploratorio()
    elif pagina == "🤖 Modelo ML":
        pagina_modelo_ml()
    elif pagina == "🎯 Predicción":
        pagina_prediccion()

if __name__ == "__main__":
    main()
