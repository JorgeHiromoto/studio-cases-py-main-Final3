import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_auc_score, roc_curve,
                             precision_recall_curve, f1_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("MODELADO DE MACHINE LEARNING - BANK MARKETING")
print("="*80)

print("\n1. CARGANDO DATOS...")
print("-"*80)
df = pd.read_csv('BankMarketing.csv', delimiter=';')
print(f"✓ Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")

print("\n2. PREPROCESAMIENTO DE DATOS...")
print("-"*80)

X = df.drop('y', axis=1)
y = df['y']

y = y.map({'no': 0, 'yes': 1})
print(f"✓ Variable objetivo convertida a binaria")
print(f"  - Clase 0 (no): {(y==0).sum()} ({(y==0).sum()/len(y)*100:.2f}%)")
print(f"  - Clase 1 (yes): {(y==1).sum()} ({(y==1).sum()/len(y)*100:.2f}%)")

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"\n✓ Variables categóricas: {len(categorical_cols)}")
print(f"  {categorical_cols}")
print(f"\n✓ Variables numéricas: {len(numerical_cols)}")
print(f"  {numerical_cols}")

print("\n✓ Codificando variables categóricas...")
le_dict = {}
X_encoded = X.copy()

for col in categorical_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col].astype(str))
    le_dict[col] = le

print(f"  - {len(categorical_cols)} columnas categóricas codificadas")

joblib.dump(le_dict, 'label_encoders.pkl')
print("✓ Label encoders guardados en 'label_encoders.pkl'")

print("\n3. DIVISIÓN DE DATOS...")
print("-"*80)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Datos divididos:")
print(f"  - Entrenamiento: {X_train.shape[0]} muestras")
print(f"  - Prueba: {X_test.shape[0]} muestras")

print("\n✓ Escalando características numéricas...")
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])

joblib.dump(scaler, 'scaler.pkl')
print("✓ Scaler guardado en 'scaler.pkl'")

print("\n4. ENTRENAMIENTO DE MODELOS...")
print("-"*80)

modelos = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

resultados = {}

for nombre, modelo in modelos.items():
    print(f"\nEntrenando {nombre}...")
    
    modelo.fit(X_train_scaled, y_train)
    
    y_pred = modelo.predict(X_test_scaled)
    y_pred_proba = modelo.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
    except:
        roc_auc = 0
    
    resultados[nombre] = {
        'modelo': modelo,
        'accuracy': accuracy,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"  ✓ Accuracy: {accuracy:.4f}")
    print(f"  ✓ F1-Score: {f1:.4f}")
    print(f"  ✓ ROC-AUC: {roc_auc:.4f}")

print("\n5. SELECCIÓN DEL MEJOR MODELO...")
print("-"*80)
mejor_modelo_nombre = max(resultados, key=lambda x: resultados[x]['f1_score'])
mejor_modelo = resultados[mejor_modelo_nombre]['modelo']

print(f"\n✓ Mejor modelo: {mejor_modelo_nombre}")
print(f"  - F1-Score: {resultados[mejor_modelo_nombre]['f1_score']:.4f}")
print(f"  - Accuracy: {resultados[mejor_modelo_nombre]['accuracy']:.4f}")
print(f"  - ROC-AUC: {resultados[mejor_modelo_nombre]['roc_auc']:.4f}")

joblib.dump(mejor_modelo, 'mejor_modelo.pkl')
print(f"\n✓ Modelo guardado en 'mejor_modelo.pkl'")

print("\n6. REPORTE DETALLADO DEL MEJOR MODELO")
print("-"*80)
y_pred_mejor = resultados[mejor_modelo_nombre]['y_pred']

print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred_mejor, 
                          target_names=['No', 'Yes']))

print("\nMatriz de Confusión:")
cm = confusion_matrix(y_test, y_pred_mejor)
print(cm)

print("\n7. GENERANDO VISUALIZACIONES...")
print("-"*80)

plt.figure(figsize=(12, 6))
nombres = list(resultados.keys())
accuracies = [resultados[m]['accuracy'] for m in nombres]
f1_scores = [resultados[m]['f1_score'] for m in nombres]

x = np.arange(len(nombres))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#3498db')
ax.bar(x + width/2, f1_scores, width, label='F1-Score', color='#2ecc71')

ax.set_xlabel('Modelos', fontsize=12)
ax.set_ylabel('Puntaje', fontsize=12)
ax.set_title('Comparación de Modelos - Métricas de Rendimiento', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(nombres, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('comparacion_modelos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: comparacion_modelos.png")

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No', 'Yes'],
            yticklabels=['No', 'Yes'])
plt.title(f'Matriz de Confusión - {mejor_modelo_nombre}', 
          fontsize=14, fontweight='bold')
plt.ylabel('Valor Real', fontsize=12)
plt.xlabel('Predicción', fontsize=12)
plt.tight_layout()
plt.savefig('matriz_confusion.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: matriz_confusion.png")

plt.figure(figsize=(10, 8))
for nombre in resultados.keys():
    fpr, tpr, _ = roc_curve(y_test, resultados[nombre]['y_pred_proba'])
    plt.plot(fpr, tpr, linewidth=2, 
             label=f'{nombre} (AUC = {resultados[nombre]["roc_auc"]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
plt.xlabel('Tasa de Falsos Positivos', fontsize=12)
plt.ylabel('Tasa de Verdaderos Positivos', fontsize=12)
plt.title('Curvas ROC - Comparación de Modelos', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('curva_roc.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: curva_roc.png")

if 'Random Forest' in resultados:
    rf_model = resultados['Random Forest']['modelo']
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(indices)), importances[indices], color='#e74c3c')
    plt.yticks(range(len(indices)), [X_encoded.columns[i] for i in indices])
    plt.xlabel('Importancia', fontsize=12)
    plt.title('Top 15 Características Más Importantes (Random Forest)', 
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('importancia_caracteristicas.png', dpi=300, bbox_inches='tight')
    print("✓ Gráfico guardado: importancia_caracteristicas.png")

info_modelo = {
    'nombre_modelo': mejor_modelo_nombre,
    'accuracy': resultados[mejor_modelo_nombre]['accuracy'],
    'f1_score': resultados[mejor_modelo_nombre]['f1_score'],
    'roc_auc': resultados[mejor_modelo_nombre]['roc_auc'],
    'categorical_cols': categorical_cols,
    'numerical_cols': numerical_cols
}
joblib.dump(info_modelo, 'info_modelo.pkl')
print("\n✓ Información del modelo guardada en 'info_modelo.pkl'")

print("\n" + "="*80)
print("MODELADO COMPLETADO EXITOSAMENTE")
print("="*80)
print("\nArchivos generados:")
print("  ✓ mejor_modelo.pkl")
print("  ✓ label_encoders.pkl")
print("  ✓ scaler.pkl")
print("  ✓ info_modelo.pkl")
print("  ✓ Visualizaciones (PNG)")
