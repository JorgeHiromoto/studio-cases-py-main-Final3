import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("Cargando datos...")
df = pd.read_csv('TelcoCustomerChurn.csv')

print("\n" + "="*80)
print("ANÁLISIS EXPLORATORIO DE DATOS - TELCO CUSTOMER CHURN")
print("="*80)

print("\n1. INFORMACIÓN GENERAL DEL DATASET")
print("-"*80)
print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
print("\nPrimeras 5 filas:")
print(df.head())

print("\nÚltimas 5 filas:")
print(df.tail())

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
    print("\nColumnas con valores faltantes:")
    print(missing[missing > 0])
    print(f"\nTotal de valores faltantes: {missing.sum()}")

print("\n4. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO (CHURN)")
print("-"*80)
print("\nConteo de la variable 'Churn' (objetivo):")
print(df['Churn'].value_counts())
print("\nProporción:")
print(df['Churn'].value_counts(normalize=True))
churn_rate = (df['Churn'] == 'Yes').sum() / len(df) * 100
print(f"\nTasa de Churn: {churn_rate:.2f}%")

print("\n5. ANÁLISIS DE VARIABLES CATEGÓRICAS")
print("-"*80)
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if col != 'customerID':  
        print(f"\n{col}:")
        print(df[col].value_counts())
        if col != 'Churn':
            churn_by_cat = df.groupby(col)['Churn'].apply(
                lambda x: (x == 'Yes').sum() / len(x) * 100
            )
            print(f"\nTasa de Churn por {col}:")
            print(churn_by_cat.round(2))

print("\n6. ANÁLISIS DE VARIABLES NUMÉRICAS")
print("-"*80)
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    print(f"\n{col}:")
    print(f"  Media: {df[col].mean():.2f}")
    print(f"  Mediana: {df[col].median():.2f}")
    print(f"  Desv. Est.: {df[col].std():.2f}")
    print(f"  Min: {df[col].min():.2f}")
    print(f"  Max: {df[col].max():.2f}")

print("\n7. ANÁLISIS DE CORRELACIÓN")
print("-"*80)
if len(numeric_cols) > 0:
    correlation_matrix = df[numeric_cols].corr()
    print("\nMatriz de correlación (variables numéricas):")
    print(correlation_matrix)

print("\n\nGenerando visualizaciones...")

plt.figure(figsize=(8, 6))
churn_counts = df['Churn'].value_counts()
colors = ['#2ecc71', '#e74c3c']
plt.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, explode=(0, 0.1))
plt.title('Distribución del Churn', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizacion_churn.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_churn.png")

plt.figure(figsize=(10, 6))
gender_churn = pd.crosstab(df['gender'], df['Churn'], normalize='index') * 100
gender_churn.plot(kind='bar', color=['#2ecc71', '#e74c3c'], width=0.7)
plt.title('Tasa de Churn por Género', fontsize=14, fontweight='bold')
plt.xlabel('Género', fontsize=12)
plt.ylabel('Porcentaje (%)', fontsize=12)
plt.xticks(rotation=0)
plt.legend(title='Churn', labels=['No', 'Sí'])
plt.tight_layout()
plt.savefig('visualizacion_churn_genero.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_churn_genero.png")

plt.figure(figsize=(12, 6))
contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
contract_churn.plot(kind='bar', color=['#2ecc71', '#e74c3c'], width=0.7)
plt.title('Tasa de Churn por Tipo de Contrato', fontsize=14, fontweight='bold')
plt.xlabel('Tipo de Contrato', fontsize=12)
plt.ylabel('Porcentaje (%)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Churn', labels=['No', 'Sí'])
plt.tight_layout()
plt.savefig('visualizacion_churn_contrato.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_churn_contrato.png")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
df[df['Churn'] == 'No']['tenure'].hist(bins=30, color='#2ecc71', alpha=0.7, label='No Churn')
df[df['Churn'] == 'Yes']['tenure'].hist(bins=30, color='#e74c3c', alpha=0.7, label='Churn')
plt.xlabel('Meses de Permanencia (Tenure)', fontsize=12)
plt.ylabel('Frecuencia', fontsize=12)
plt.legend()
plt.title('Distribución de Tenure por Churn', fontsize=12, fontweight='bold')

plt.subplot(1, 2, 2)
df.boxplot(column='tenure', by='Churn', ax=plt.gca())
plt.title('Tenure por Churn (Boxplot)', fontsize=12, fontweight='bold')
plt.suptitle('')
plt.xlabel('Churn', fontsize=12)
plt.ylabel('Meses de Permanencia', fontsize=12)
plt.tight_layout()
plt.savefig('visualizacion_tenure.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_tenure.png")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
df[df['Churn'] == 'No']['MonthlyCharges'].hist(bins=30, color='#2ecc71', alpha=0.7, label='No Churn')
df[df['Churn'] == 'Yes']['MonthlyCharges'].hist(bins=30, color='#e74c3c', alpha=0.7, label='Churn')
plt.xlabel('Cargos Mensuales ($)', fontsize=12)
plt.ylabel('Frecuencia', fontsize=12)
plt.legend()
plt.title('Distribución de Cargos Mensuales', fontsize=12, fontweight='bold')

plt.subplot(1, 2, 2)
df.boxplot(column='MonthlyCharges', by='Churn', ax=plt.gca())
plt.title('Cargos Mensuales por Churn (Boxplot)', fontsize=12, fontweight='bold')
plt.suptitle('')
plt.xlabel('Churn', fontsize=12)
plt.ylabel('Cargos Mensuales ($)', fontsize=12)
plt.tight_layout()
plt.savefig('visualizacion_cargos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_cargos.png")

if len(numeric_cols) > 1:
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Mapa de Calor - Correlación entre Variables Numéricas', 
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('visualizacion_correlacion.png', dpi=300, bbox_inches='tight')
    print("✓ Gráfico guardado: visualizacion_correlacion.png")

plt.figure(figsize=(12, 6))
payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index') * 100
payment_churn.plot(kind='barh', color=['#2ecc71', '#e74c3c'])
plt.title('Tasa de Churn por Método de Pago', fontsize=14, fontweight='bold')
plt.xlabel('Porcentaje (%)', fontsize=12)
plt.ylabel('Método de Pago', fontsize=12)
plt.legend(title='Churn', labels=['No', 'Sí'])
plt.tight_layout()
plt.savefig('visualizacion_churn_pago.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_churn_pago.png")

services = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.ravel()

for idx, service in enumerate(services):
    if service in df.columns:
        service_churn = pd.crosstab(df[service], df['Churn'], normalize='index') * 100
        service_churn.plot(kind='bar', ax=axes[idx], color=['#2ecc71', '#e74c3c'], legend=False)
        axes[idx].set_title(f'{service}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('')
        axes[idx].set_ylabel('Porcentaje (%)', fontsize=10)
        axes[idx].tick_params(axis='x', rotation=45)

plt.suptitle('Tasa de Churn por Servicios Adicionales', fontsize=16, fontweight='bold', y=0.995)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, ['No Churn', 'Churn'], loc='upper right', bbox_to_anchor=(0.98, 0.98))
plt.tight_layout()
plt.savefig('visualizacion_servicios.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: visualizacion_servicios.png")

print("\n" + "="*80)
print("ANÁLISIS EXPLORATORIO COMPLETADO")
print("="*80)
print("\nResumen de hallazgos:")
print(f"  • Total de clientes: {len(df):,}")
print(f"  • Tasa de Churn: {churn_rate:.2f}%")
print(f"  • Clientes que se fueron: {(df['Churn'] == 'Yes').sum():,}")
print(f"  • Clientes que permanecen: {(df['Churn'] == 'No').sum():,}")
