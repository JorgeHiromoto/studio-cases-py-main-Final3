"""
Modelo de Machine Learning - Insurance Company
Predicción de Renovación de Pólizas de Seguros
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def cargar_y_preparar_datos():
    """Carga y prepara los datos para el modelo"""
    print("=" * 80)
    print("ENTRENAMIENTO DE MODELO ML - INSURANCE COMPANY")
    print("=" * 80)
    
    df = pd.read_csv('InsuranceCompany.csv')
    print(f"\n📊 Dataset cargado: {df.shape[0]:,} registros")
    
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    
    X = df.drop('renewal', axis=1)
    y = df['renewal']
    
    print(f"\nVariable objetivo: 'renewal'")
    print(f"   Distribución:")
    for valor, cantidad in y.value_counts().items():
        porcentaje = (cantidad / len(y)) * 100
        label = "Sí renueva" if valor == 1 else "No renueva"
        print(f"   - {label} ({valor}): {cantidad:,} ({porcentaje:.2f}%)")
    
    return X, y

def preprocesar_datos(X, y):
    """Preprocesa los datos (encoding y escalado)"""
    print("\n" + "=" * 80)
    print("PREPROCESAMIENTO DE DATOS")
    print("=" * 80)
    
    X_processed = X.copy()

    print("\n🔍 Tratando valores nulos...")
    for col in X_processed.columns:
        if X_processed[col].isnull().sum() > 0:
            if X_processed[col].dtype in ['float64', 'int64']:
                X_processed[col].fillna(X_processed[col].median(), inplace=True)
                print(f"   - {col}: {X_processed[col].isnull().sum()} nulos → rellenados con mediana")
            else:
                X_processed[col].fillna(X_processed[col].mode()[0], inplace=True)
                print(f"   - {col}: {X_processed[col].isnull().sum()} nulos → rellenados con moda")
    
    if X_processed.isnull().sum().sum() == 0:
        print("No hay valores nulos")
    
    print("\nCodificando variables categóricas...")
    label_encoders = {}
    categorical_cols = X_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        X_processed[col] = le.fit_transform(X_processed[col].astype(str))
        label_encoders[col] = le
        print(f"   - {col}: {len(le.classes_)} categorías únicas")

    print("\n  Dividiendo datos...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   - Train: {len(X_train):,} registros ({len(X_train)/len(X_processed)*100:.1f}%)")
    print(f"   - Test:  {len(X_test):,} registros ({len(X_test)/len(X_processed)*100:.1f}%)")

    print("\n📏 Escalando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("    StandardScaler aplicado")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, label_encoders, scaler, X_processed.columns.tolist()

def entrenar_modelos(X_train, X_test, y_train, y_test):
    """Entrena múltiples modelos y compara resultados"""
    print("\n" + "=" * 80)
    print("ENTRENAMIENTO DE MODELOS")
    print("=" * 80)
    

    modelos = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5, learning_rate=0.1)
    }
    
    resultados = {}
    
    for nombre, modelo in modelos.items():
        print(f"\n🤖 Entrenando {nombre}...")
        

        modelo.fit(X_train, y_train)

        y_pred = modelo.predict(X_test)
        y_pred_proba = modelo.predict_proba(X_test)[:, 1]
        

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        resultados[nombre] = {
            'modelo': modelo,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"    Entrenado - ROC-AUC: {roc_auc:.4f}, Accuracy: {accuracy:.4f}")
    
    return resultados

def mostrar_comparacion(resultados):
    """Muestra comparación de modelos"""
    print("\n" + "=" * 80)
    print("COMPARACIÓN DE MODELOS")
    print("=" * 80)
    
    df_resultados = pd.DataFrame({
        'Modelo': list(resultados.keys()),
        'Accuracy': [r['accuracy'] for r in resultados.values()],
        'Precision': [r['precision'] for r in resultados.values()],
        'Recall': [r['recall'] for r in resultados.values()],
        'F1-Score': [r['f1_score'] for r in resultados.values()],
        'ROC-AUC': [r['roc_auc'] for r in resultados.values()]
    })
    
    print("\n📊 Métricas de todos los modelos:")
    print(df_resultados.to_string(index=False))
    
    print("\n📈 Generando visualización comparativa...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    metricas = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    for idx, metrica in enumerate(metricas):
        ax = axes[idx // 3, idx % 3]
        valores = df_resultados[metrica].values
        barras = ax.bar(df_resultados['Modelo'], valores, color=colors[idx], alpha=0.7, edgecolor='black')
        
        ax.set_ylabel(metrica, fontsize=12, fontweight='bold')
        ax.set_title(f'Comparación: {metrica}', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.05])
        ax.grid(axis='y', alpha=0.3)
        ax.set_xticklabels(df_resultados['Modelo'], rotation=45, ha='right')
        
        for i, (barra, valor) in enumerate(zip(barras, valores)):
            ax.text(barra.get_x() + barra.get_width()/2, valor + 0.02, 
                   f'{valor:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax = axes[1, 2]
    x = np.arange(len(df_resultados))
    width = 0.15
    
    for i, metrica in enumerate(metricas):
        offset = width * (i - 2)
        ax.bar(x + offset, df_resultados[metrica], width, label=metrica, alpha=0.7, edgecolor='black')
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Comparación General', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_resultados['Modelo'], rotation=45, ha='right')
    ax.legend(fontsize=9)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparacion_modelos.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    Guardado: comparacion_modelos.png")
    
    return df_resultados

def seleccionar_mejor_modelo(resultados, df_resultados):
    """Selecciona el mejor modelo basado en ROC-AUC"""
    print("\n" + "=" * 80)
    print("SELECCIÓN DEL MEJOR MODELO")
    print("=" * 80)
    
    mejor_idx = df_resultados['ROC-AUC'].idxmax()
    mejor_nombre = df_resultados.loc[mejor_idx, 'Modelo']
    mejor_modelo_info = resultados[mejor_nombre]
    
    print(f"\n Mejor modelo: {mejor_nombre}")
    print(f"\n Métricas del mejor modelo:")
    print(f"   - Accuracy:  {mejor_modelo_info['accuracy']:.4f} ({mejor_modelo_info['accuracy']*100:.2f}%)")
    print(f"   - Precision: {mejor_modelo_info['precision']:.4f} ({mejor_modelo_info['precision']*100:.2f}%)")
    print(f"   - Recall:    {mejor_modelo_info['recall']:.4f} ({mejor_modelo_info['recall']*100:.2f}%)")
    print(f"   - F1-Score:  {mejor_modelo_info['f1_score']:.4f} ({mejor_modelo_info['f1_score']*100:.2f}%)")
    print(f"   - ROC-AUC:   {mejor_modelo_info['roc_auc']:.4f} ({mejor_modelo_info['roc_auc']*100:.2f}%)")
    
    return mejor_nombre, mejor_modelo_info

def analisis_detallado_mejor_modelo(nombre_modelo, modelo_info, y_test, feature_names):
    """Realiza análisis detallado del mejor modelo"""
    print("\n" + "=" * 80)
    print("ANÁLISIS DETALLADO DEL MEJOR MODELO")
    print("=" * 80)
    
    y_pred = modelo_info['y_pred']

    print("\n Matriz de Confusión:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0], 
                xticklabels=['No Renueva', 'Sí Renueva'],
                yticklabels=['No Renueva', 'Sí Renueva'],
                cbar_kws={'label': 'Cantidad'})
    ax[0].set_ylabel('Valor Real', fontsize=12, fontweight='bold')
    ax[0].set_xlabel('Predicción', fontsize=12, fontweight='bold')
    ax[0].set_title(f'Matriz de Confusión - {nombre_modelo}', fontsize=14, fontweight='bold')
    
    tn, fp, fn, tp = cm.ravel()

    metricas_cm = {
        'True Positives': tp,
        'True Negatives': tn,
        'False Positives': fp,
        'False Negatives': fn
    }
    
    colors_cm = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
    bars = ax[1].bar(metricas_cm.keys(), metricas_cm.values(), color=colors_cm, alpha=0.7, edgecolor='black')
    ax[1].set_ylabel('Cantidad', fontsize=12, fontweight='bold')
    ax[1].set_title('Desglose de Predicciones', fontsize=14, fontweight='bold')
    ax[1].set_xticklabels(metricas_cm.keys(), rotation=45, ha='right')
    ax[1].grid(axis='y', alpha=0.3)
    
    for bar, valor in zip(bars, metricas_cm.values()):
        ax[1].text(bar.get_x() + bar.get_width()/2, valor + max(metricas_cm.values())*0.01,
                  f'{valor:,}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('matriz_confusion_mejor_modelo.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n   Guardado: matriz_confusion_mejor_modelo.png")
    
    print("\n📋 Reporte de Clasificación:")
    print(classification_report(y_test, y_pred, target_names=['No Renueva', 'Sí Renueva']))
    
    modelo = modelo_info['modelo']
    if hasattr(modelo, 'feature_importances_'):
        importancias = modelo.feature_importances_
        num_features = len(importancias)
        top_n = min(15, num_features)
        
        print(f"\n🔍 Importancia de Features (Top {top_n}):")
        indices = np.argsort(importancias)[::-1][:top_n]
        
        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))
        colors_features = plt.cm.viridis(np.linspace(0, 1, top_n))
        bars = ax.barh(range(top_n), importancias[indices], color=colors_features, alpha=0.7, edgecolor='black')
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importancia', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Features Más Importantes - {nombre_modelo}', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        for i, (bar, valor) in enumerate(zip(bars, importancias[indices])):
            ax.text(valor + 0.002, bar.get_y() + bar.get_height()/2,
                   f'{valor:.4f}', va='center', fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('importancia_features.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    Guardado: importancia_features.png")
        
        for i in range(min(10, len(indices))):
            print(f"   {i+1}. {feature_names[indices[i]]}: {importancias[indices[i]]:.4f}")

def guardar_modelo(modelo_info, label_encoders, scaler, feature_names, nombre_modelo, metricas):
    """Guarda el modelo y objetos necesarios"""
    print("\n" + "=" * 80)
    print("GUARDANDO MODELO")
    print("=" * 80)
    
    joblib.dump(modelo_info['modelo'], 'mejor_modelo.pkl')
    print("\n Archivos guardados:")
    print("    mejor_modelo.pkl")
    
    joblib.dump(label_encoders, 'label_encoders.pkl')
    print("   ✅ label_encoders.pkl")
    

    joblib.dump(scaler, 'scaler.pkl')
    print("   ✅ scaler.pkl")
    

    info_modelo = {
        'nombre_modelo': nombre_modelo,
        'feature_names': feature_names,
        'metricas': metricas
    }
    joblib.dump(info_modelo, 'info_modelo.pkl')
    print("    info_modelo.pkl")

def main():
    """Función principal"""

    X, y = cargar_y_preparar_datos()
    

    X_train, X_test, y_train, y_test, label_encoders, scaler, feature_names = preprocesar_datos(X, y)
    

    resultados = entrenar_modelos(X_train, X_test, y_train, y_test)
    

    df_resultados = mostrar_comparacion(resultados)
    

    mejor_nombre, mejor_modelo_info = seleccionar_mejor_modelo(resultados, df_resultados)
    
   
    analisis_detallado_mejor_modelo(mejor_nombre, mejor_modelo_info, y_test, feature_names)
    

    metricas = {
        'accuracy': mejor_modelo_info['accuracy'],
        'precision': mejor_modelo_info['precision'],
        'recall': mejor_modelo_info['recall'],
        'f1_score': mejor_modelo_info['f1_score'],
        'roc_auc': mejor_modelo_info['roc_auc']
    }
    guardar_modelo(mejor_modelo_info, label_encoders, scaler, feature_names, mejor_nombre, metricas)
    
    print("\n" + "=" * 80)
    print(" PROCESO COMPLETADO EXITOSAMENTE")
    print("=" * 80)
    print(f"\n Modelo '{mejor_nombre}' listo para predicciones")
    print(f" ROC-AUC: {mejor_modelo_info['roc_auc']:.4f}")
    print(f" Archivos generados: mejor_modelo.pkl, label_encoders.pkl, scaler.pkl, info_modelo.pkl\n")

if __name__ == "__main__":
    main()
