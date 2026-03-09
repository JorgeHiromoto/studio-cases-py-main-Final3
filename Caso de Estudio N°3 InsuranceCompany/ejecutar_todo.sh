#!/bin/bash

# Script de ejecución completa - Insurance Company
# Ejecuta todo el pipeline de análisis y modelado

echo "=========================================="
echo "🏥 INSURANCE COMPANY - Pipeline Completo"
echo "=========================================="

# Verificar que el entorno virtual esté activado
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo ""
    echo "⚠️  ADVERTENCIA: El entorno virtual no está activado"
    echo "   Activando entorno virtual..."
    source venv/bin/activate
    
    if [ $? -ne 0 ]; then
        echo "❌ Error: No se pudo activar el entorno virtual"
        echo "   Por favor, ejecuta: source venv/bin/activate"
        exit 1
    fi
    echo "✅ Entorno virtual activado"
fi

echo ""
echo "=========================================="
echo "📊 Paso 1: Análisis Exploratorio"
echo "=========================================="
python analisis_exploratorio.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Error en el análisis exploratorio"
    exit 1
fi

echo ""
echo "=========================================="
echo "🤖 Paso 2: Entrenamiento de Modelos ML"
echo "=========================================="
python modelo_ml.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Error en el entrenamiento de modelos"
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ PIPELINE COMPLETADO EXITOSAMENTE"
echo "=========================================="
echo ""
echo "📁 Archivos generados:"
echo "   - 10 visualizaciones de análisis exploratorio (.png)"
echo "   - 3 visualizaciones de modelos (.png)"
echo "   - mejor_modelo.pkl"
echo "   - label_encoders.pkl"
echo "   - scaler.pkl"
echo "   - info_modelo.pkl"
echo ""
echo "🚀 Para ejecutar la aplicación web:"
echo "   streamlit run app_streamlit.py"
echo ""
echo "=========================================="
