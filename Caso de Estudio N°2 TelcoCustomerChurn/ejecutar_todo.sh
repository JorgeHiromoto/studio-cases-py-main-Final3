#!/bin/bash

# Script de ejecución completa del proyecto Telco Customer Churn
# Este script ejecuta todos los pasos del análisis en orden

echo "=============================================="
echo "  TELCO CUSTOMER CHURN - ANÁLISIS COMPLETO"
echo "=============================================="
echo ""

# Verificar que estamos en el directorio correcto
if [ ! -f "TelcoCustomerChurn.csv" ]; then
    echo "❌ Error: No se encuentra TelcoCustomerChurn.csv"
    echo "   Asegúrate de estar en el directorio correcto"
    exit 1
fi

# Activar entorno virtual
echo "📦 Activando entorno virtual..."
if [ -d "venv" ]; then
    source venv/bin/activate
    echo "✅ Entorno virtual activado"
else
    echo "❌ Error: No se encuentra el entorno virtual"
    echo "   Ejecuta: python3 -m venv venv"
    exit 1
fi

echo ""
echo "=============================================="
echo "  PASO 1: ANÁLISIS EXPLORATORIO"
echo "=============================================="
echo ""
python analisis_exploratorio.py
if [ $? -ne 0 ]; then
    echo "❌ Error en el análisis exploratorio"
    exit 1
fi

echo ""
echo "✅ Análisis exploratorio completado"
echo ""
read -p "Presiona Enter para continuar con el entrenamiento del modelo..."

echo ""
echo "=============================================="
echo "  PASO 2: ENTRENAMIENTO DE MODELOS ML"
echo "=============================================="
echo ""
python modelo_ml.py
if [ $? -ne 0 ]; then
    echo "❌ Error en el entrenamiento de modelos"
    exit 1
fi

echo ""
echo "✅ Modelos entrenados exitosamente"
echo ""
read -p "Presiona Enter para abrir la aplicación Streamlit..."

echo ""
echo "=============================================="
echo "  PASO 3: APLICACIÓN STREAMLIT"
echo "=============================================="
echo ""
echo "🚀 Iniciando aplicación web..."
echo "   La aplicación se abrirá en http://localhost:8501"
echo ""
echo "   Para detener la aplicación, presiona Ctrl+C"
echo ""

streamlit run app_streamlit.py
