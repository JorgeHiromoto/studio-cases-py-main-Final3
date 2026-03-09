import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("Cargando datos...")
df = pd.read_csv('BankMarketing.csv', delimiter=';')

print("\n" + "="*80)
print("ANÁLISIS EXPLORATORIO DE DATOS - BANK MARKETING")
print("="*80)

print("\n1. INFORMACIÓN GENERAL DEL DATASET")
print("-"*80)
print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
print("\nPrimeras 5 filas:")
print(df.head())

print("\nTipos de datos:")
print(df.dtypes)

print("\nInformación del DataFrame:")
print(df.info())

print("\n2. ESTADÍSTICAS DESCRIPTIVAS")
print("-"*80)
print("\nVariables numéricas:")
print(df.describe())

print("\n3. VALORES FALTANTES")
print("-"*80)
missing = df.isnull().sum()
if missing.sum() == 0:
    print("No hay valores faltantes en el dataset")
else:
    print(missing[missing > 0])

print("\n4. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO")
print("-"*80)
print("\nConteo de la variable 'y' (objetivo):")
print(df['y'].value_counts())
print("\nProporción:")
print(df['y'].value_counts(normalize=True))

print("\n5. ANÁLISIS DE VARIABLES CATEGÓRICAS")
print("-"*80)
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if col != 'y':
        print(f"\n{col}:")
        print(df[col].value_counts().head(10))

print("\n6. ANÁLISIS DE CORRELACIÓN")
print("-"*80)
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_cols].corr()
print("\nMatriz de correlación (variables numéricas):")
print(correlation_matrix)

print("\n\nGenerando visualizaciones...")

plt.figure(figsize=(8, 6))
df['y'].value_counts().plot(kind='bar', color=['#e74c3c', '#2ecc71'])
plt.title('Distribución de la Variable Objetivo (y)', fontsize=14, fontweight='bold')
plt.xlabel('Respuesta', fontsize=12)
plt.ylabel('Frecuencia', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('visualizacion_objetivo.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_objetivo.png")

plt.figure(figsize=(10, 6))
plt.hist(df['age'], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
plt.title('Distribución de Edad de los Clientes', fontsize=14, fontweight='bold')
plt.xlabel('Edad', fontsize=12)
plt.ylabel('Frecuencia', fontsize=12)
plt.axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df["age"].mean():.1f}')
plt.legend()
plt.tight_layout()
plt.savefig('visualizacion_edad.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_edad.png")

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, linewidths=1)
plt.title('Mapa de Calor - Correlación entre Variables Numéricas', 
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizacion_correlacion.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_correlacion.png")

plt.figure(figsize=(12, 6))
df['job'].value_counts().head(10).plot(kind='barh', color='#9b59b6')
plt.title('Top 10 Ocupaciones de los Clientes', fontsize=14, fontweight='bold')
plt.xlabel('Frecuencia', fontsize=12)
plt.ylabel('Ocupación', fontsize=12)
plt.tight_layout()
plt.savefig('visualizacion_trabajos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_trabajos.png")

print("\n" + "="*80)
print("ANÁLISIS EXPLORATORIO COMPLETADO")
print("="*80)
