"""
Análisis Exploratorio de Datos - Insurance Company
Caso de Estudio: Predicción de Renovación de Pólizas de Seguros
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def cargar_datos():
    """Carga el dataset de seguros"""
    print("=" * 80)
    print("ANÁLISIS EXPLORATORIO - INSURANCE COMPANY")
    print("=" * 80)
    
    df = pd.read_csv('InsuranceCompany.csv')
    print(f"\n📊 Dataset cargado exitosamente")
    print(f"   Dimensiones: {df.shape[0]:,} filas x {df.shape[1]} columnas\n")
    
    return df

def informacion_general(df):
    """Muestra información general del dataset"""
    print("\n" + "=" * 80)
    print("1. INFORMACIÓN GENERAL DEL DATASET")
    print("=" * 80)
    
    print(f"\n📋 Columnas del dataset:")
    print(df.columns.tolist())
    
    print(f"\n📊 Tipos de datos:")
    print(df.dtypes)
    
    print(f"\n🔍 Valores nulos:")
    nulos = df.isnull().sum()
    if nulos.sum() > 0:
        print(nulos[nulos > 0])
    else:
        print("No hay valores nulos en el dataset")
    
    print(f"\n📈 Estadísticas descriptivas:")
    print(df.describe())
    
    print(f"\nVariable Objetivo: 'renewal' (Renovación de Póliza)")
    print(f"   Distribución:")
    value_counts = df['renewal'].value_counts()
    for valor, cantidad in value_counts.items():
        porcentaje = (cantidad / len(df)) * 100
        label = "Sí renueva" if valor == 1 else "No renueva"
        print(f"   - {label} ({valor}): {cantidad:,} ({porcentaje:.2f}%)")
    
    ratio = value_counts.max() / value_counts.min()
    print(f"   ⚖️  Ratio de desbalance: {ratio:.2f}:1")
    if ratio > 3:
        print(f"Dataset DESBALANCEADO - Se requieren métricas especializadas")

def analisis_variables_categoricas(df):
    """Analiza las variables categóricas"""
    print("\n" + "=" * 80)
    print("2. ANÁLISIS DE VARIABLES CATEGÓRICAS")
    print("=" * 80)
    
    categoricas = df.select_dtypes(include=['object']).columns
    
    for col in categoricas:
        print(f"\n {col}:")
        print(df[col].value_counts())

def visualizaciones(df):
    """Genera visualizaciones del análisis exploratorio"""
    print("\n" + "=" * 80)
    print("3. GENERACIÓN DE VISUALIZACIONES")
    print("=" * 80)
    
    print("\n Generando visualización 1: Distribución de Renovación...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    renewal_counts = df['renewal'].value_counts()
    colors = ['#e74c3c', '#2ecc71']
    ax[0].bar(['No Renueva', 'Sí Renueva'], renewal_counts.values, color=colors, alpha=0.7, edgecolor='black')
    ax[0].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Renovación de Pólizas', fontsize=14, fontweight='bold')
    ax[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(renewal_counts.values):
        ax[0].text(i, v + 1000, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')
    
    ax[1].pie(renewal_counts.values, labels=['No Renueva', 'Sí Renueva'], autopct='%1.1f%%',
              colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    ax[1].set_title('Proporción de Renovación', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('01_distribucion_renovacion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 01_distribucion_renovacion.png")
    
    print("\nGenerando visualización 2: Distribución de Edad...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    df['age_in_years'] = df['age_in_days'] / 365.25
    
    ax[0].hist(df['age_in_years'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Edad (años)', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Edad de Clientes', fontsize=14, fontweight='bold')
    ax[0].axvline(df['age_in_years'].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df["age_in_years"].mean():.1f}')
    ax[0].axvline(df['age_in_years'].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df["age_in_years"].median():.1f}')
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    
    df.boxplot(column='age_in_years', by='renewal', ax=ax[1])
    ax[1].set_xlabel('Renovación (0=No, 1=Sí)', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Edad (años)', fontsize=12, fontweight='bold')
    ax[1].set_title('Edad por Estado de Renovación', fontsize=14, fontweight='bold')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig('02_distribucion_edad.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 02_distribucion_edad.png")

    print("\nGenerando visualización 3: Análisis de Ingresos...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    ax[0].hist(df['Income'], bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Ingresos', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Ingresos', fontsize=14, fontweight='bold')
    ax[0].axvline(df['Income'].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {df["Income"].mean():,.0f}')
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    df.boxplot(column='Income', by='renewal', ax=ax[1])
    ax[1].set_xlabel('Renovación (0=No, 1=Sí)', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Ingresos', fontsize=12, fontweight='bold')
    ax[1].set_title('Ingresos por Estado de Renovación', fontsize=14, fontweight='bold')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig('03_analisis_ingresos.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 03_analisis_ingresos.png")

    print("\n📊 Generando visualización 4: Análisis de Primas...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    premium_counts = df['premium'].value_counts().sort_index()
    ax[0].bar(premium_counts.index, premium_counts.values, color='#e67e22', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Monto de Prima', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Montos de Prima', fontsize=14, fontweight='bold')
    ax[0].grid(axis='y', alpha=0.3)

    renewal_premium = df.groupby(['premium', 'renewal']).size().unstack(fill_value=0)
    renewal_premium.plot(kind='bar', ax=ax[1], color=['#e74c3c', '#2ecc71'], alpha=0.7, edgecolor='black')
    ax[1].set_xlabel('Monto de Prima', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[1].set_title('Prima vs Renovación', fontsize=14, fontweight='bold')
    ax[1].legend(['No Renueva', 'Sí Renueva'])
    ax[1].set_xticklabels(ax[1].get_xticklabels(), rotation=45)
    ax[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('04_analisis_primas.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 04_analisis_primas.png")
 
    print("\nGenerando visualización 5: Análisis de Pagos Atrasados...")
    fig, ax = plt.subplots(2, 2, figsize=(14, 12))

    ax[0, 0].hist([df[df['renewal']==0]['Count_3-6_months_late'].dropna(),
                   df[df['renewal']==1]['Count_3-6_months_late'].dropna()],
                  bins=20, label=['No Renueva', 'Sí Renueva'], color=['#e74c3c', '#2ecc71'], alpha=0.7, edgecolor='black')
    ax[0, 0].set_xlabel('Pagos Atrasados 3-6 Meses', fontsize=11, fontweight='bold')
    ax[0, 0].set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    ax[0, 0].set_title('Distribución: Pagos 3-6 Meses Atrasados', fontsize=12, fontweight='bold')
    ax[0, 0].legend()
    ax[0, 0].grid(alpha=0.3)
    
    ax[0, 1].hist([df[df['renewal']==0]['Count_6-12_months_late'].dropna(),
                   df[df['renewal']==1]['Count_6-12_months_late'].dropna()],
                  bins=20, label=['No Renueva', 'Sí Renueva'], color=['#e74c3c', '#2ecc71'], alpha=0.7, edgecolor='black')
    ax[0, 1].set_xlabel('Pagos Atrasados 6-12 Meses', fontsize=11, fontweight='bold')
    ax[0, 1].set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    ax[0, 1].set_title('Distribución: Pagos 6-12 Meses Atrasados', fontsize=12, fontweight='bold')
    ax[0, 1].legend()
    ax[0, 1].grid(alpha=0.3)

    ax[1, 0].hist([df[df['renewal']==0]['Count_more_than_12_months_late'].dropna(),
                   df[df['renewal']==1]['Count_more_than_12_months_late'].dropna()],
                  bins=20, label=['No Renueva', 'Sí Renueva'], color=['#e74c3c', '#2ecc71'], alpha=0.7, edgecolor='black')
    ax[1, 0].set_xlabel('Pagos Atrasados >12 Meses', fontsize=11, fontweight='bold')
    ax[1, 0].set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    ax[1, 0].set_title('Distribución: Pagos >12 Meses Atrasados', fontsize=12, fontweight='bold')
    ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.3)

    late_payment_data = {
        '3-6 Meses': [df[df['renewal']==0]['Count_3-6_months_late'].mean(),
                      df[df['renewal']==1]['Count_3-6_months_late'].mean()],
        '6-12 Meses': [df[df['renewal']==0]['Count_6-12_months_late'].mean(),
                       df[df['renewal']==1]['Count_6-12_months_late'].mean()],
        '>12 Meses': [df[df['renewal']==0]['Count_more_than_12_months_late'].mean(),
                      df[df['renewal']==1]['Count_more_than_12_months_late'].mean()]
    }
    
    x = np.arange(len(late_payment_data))
    width = 0.35
    
    ax[1, 1].bar(x - width/2, [late_payment_data['3-6 Meses'][0], late_payment_data['6-12 Meses'][0], late_payment_data['>12 Meses'][0]],
                 width, label='No Renueva', color='#e74c3c', alpha=0.7, edgecolor='black')
    ax[1, 1].bar(x + width/2, [late_payment_data['3-6 Meses'][1], late_payment_data['6-12 Meses'][1], late_payment_data['>12 Meses'][1]],
                 width, label='Sí Renueva', color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax[1, 1].set_xlabel('Período de Atraso', fontsize=11, fontweight='bold')
    ax[1, 1].set_ylabel('Promedio de Pagos Atrasados', fontsize=11, fontweight='bold')
    ax[1, 1].set_title('Comparación: Promedio de Pagos Atrasados', fontsize=12, fontweight='bold')
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels(late_payment_data.keys())
    ax[1, 1].legend()
    ax[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('05_analisis_pagos_atrasados.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 05_analisis_pagos_atrasados.png")

    print("\nGenerando visualización 6: Análisis de Canales de Sourcing...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    channel_counts = df['sourcing_channel'].value_counts()
    ax[0].bar(channel_counts.index, channel_counts.values, color='#1abc9c', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Canal de Sourcing', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución por Canal de Sourcing', fontsize=14, fontweight='bold')
    ax[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(channel_counts.values):
        ax[0].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

    channel_renewal = df.groupby('sourcing_channel')['renewal'].mean() * 100
    ax[1].bar(channel_renewal.index, channel_renewal.values, color='#16a085', alpha=0.7, edgecolor='black')
    ax[1].set_xlabel('Canal de Sourcing', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Tasa de Renovación (%)', fontsize=12, fontweight='bold')
    ax[1].set_title('Tasa de Renovación por Canal', fontsize=14, fontweight='bold')
    ax[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(channel_renewal.values):
        ax[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('06_analisis_canales.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 06_analisis_canales.png")

    print("\nGenerando visualización 7: Análisis de Tipo de Residencia...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    residence_counts = df['residence_area_type'].value_counts()
    ax[0].bar(residence_counts.index, residence_counts.values, color='#f39c12', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Tipo de Residencia', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución por Tipo de Residencia', fontsize=14, fontweight='bold')
    ax[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(residence_counts.values):
        ax[0].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

    residence_renewal = df.groupby('residence_area_type')['renewal'].mean() * 100
    ax[1].bar(residence_renewal.index, residence_renewal.values, color='#e67e22', alpha=0.7, edgecolor='black')
    ax[1].set_xlabel('Tipo de Residencia', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Tasa de Renovación (%)', fontsize=12, fontweight='bold')
    ax[1].set_title('Tasa de Renovación por Tipo de Residencia', fontsize=14, fontweight='bold')
    ax[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(residence_renewal.values):
        ax[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('07_analisis_residencia.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 07_analisis_residencia.png")

    print("\n📊 Generando visualización 8: Matriz de Correlación...")
    fig, ax = plt.subplots(figsize=(12, 10))

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation = df[numeric_cols].corr()

    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Matriz de Correlación - Variables Numéricas', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('08_matriz_correlacion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ Guardado: 08_matriz_correlacion.png")

    print("\n📊 Generando visualización 9: Análisis de Score de Suscripción...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    ax[0].hist(df['application_underwriting_score'].dropna(), bins=50, color='#8e44ad', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Score de Suscripción', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Score de Suscripción', fontsize=14, fontweight='bold')
    ax[0].axvline(df['application_underwriting_score'].mean(), color='red', linestyle='--', 
                  linewidth=2, label=f'Media: {df["application_underwriting_score"].mean():.2f}')
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    df.boxplot(column='application_underwriting_score', by='renewal', ax=ax[1])
    ax[1].set_xlabel('Renovación (0=No, 1=Sí)', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Score de Suscripción', fontsize=12, fontweight='bold')
    ax[1].set_title('Score por Estado de Renovación', fontsize=14, fontweight='bold')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig('09_analisis_score.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 09_analisis_score.png")

    print("\n📊 Generando visualización 10: Análisis de Primas Pagadas...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    premiums_paid_counts = df['no_of_premiums_paid'].value_counts().sort_index()
    ax[0].bar(premiums_paid_counts.index, premiums_paid_counts.values, color='#27ae60', alpha=0.7, edgecolor='black')
    ax[0].set_xlabel('Número de Primas Pagadas', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('Cantidad de Clientes', fontsize=12, fontweight='bold')
    ax[0].set_title('Distribución de Primas Pagadas', fontsize=14, fontweight='bold')
    ax[0].grid(axis='y', alpha=0.3)

    premiums_renewal = df.groupby('no_of_premiums_paid')['renewal'].mean() * 100
    ax[1].plot(premiums_renewal.index, premiums_renewal.values, marker='o', linewidth=2, 
               markersize=8, color='#2ecc71')
    ax[1].set_xlabel('Número de Primas Pagadas', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Tasa de Renovación (%)', fontsize=12, fontweight='bold')
    ax[1].set_title('Tasa de Renovación vs Primas Pagadas', fontsize=14, fontweight='bold')
    ax[1].grid(alpha=0.3)
    ax[1].set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig('10_analisis_primas_pagadas.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Guardado: 10_analisis_primas_pagadas.png")

def main():
    """Función principal"""
    df = cargar_datos()

    informacion_general(df)

    analisis_variables_categoricas(df)

    visualizaciones(df)
    
    print("\n" + "=" * 80)
    print("ANÁLISIS EXPLORATORIO COMPLETADO")
    print("=" * 80)
    print("\nSe han generado 10 visualizaciones en formato PNG")
    print("Los archivos están listos para su análisis y presentación\n")

if __name__ == "__main__":
    main()
