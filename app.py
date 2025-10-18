import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from scipy.stats import skew, kurtosis, normaltest, shapiro
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Análisis Estadístico Avanzado",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado mejorado
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
    }
    
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.2);
        color: white;
        border: none;
    }
    
    .stMetric > label {
        color: rgba(255, 255, 255, 0.8);
        font-weight: 500;
    }
    
    .stTabs [data-baseweb="tab-list"] button {
        font-weight: 600;
        font-size: 16px;
        padding: 15px 20px;
        border-radius: 10px 10px 0 0;
        background: rgba(255, 255, 255, 0.6);
        color: #667eea;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab-list"] button:hover {
        background: rgba(102, 126, 234, 0.1);
        transform: translateY(-2px);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    .info-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.2);
    }
    
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(17, 153, 142, 0.2);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: #333;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(250, 112, 154, 0.2);
    }
    
    .title-main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #667eea;
        font-size: 1.2em;
        margin-bottom: 2rem;
    }
    
    h2 {
        color: #667eea;
        font-weight: 700;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
    }
    
    h3 {
        color: #764ba2;
        font-weight: 600;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }
    
    .metric-stat {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 0.5rem 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    .stDataFrame {
        background: white;
        border-radius: 15px;
        padding: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="title-main">📊 Análisis Estadístico Avanzado</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">🎯 Herramienta integral de análisis de datos masivos con IA</p>', unsafe_allow_html=True)

# Barra lateral mejorada
with st.sidebar:
    st.markdown("## ⚙️ Configuración")
    uploaded_file = st.file_uploader(
        "📤 Carga tu archivo (CSV o Excel)",
        type=['csv', 'xlsx', 'xls'],
        help="Sube un archivo con datos para analizar"
    )
    
    st.markdown("---")
    st.markdown("### 📋 Información de la App")
    st.info("✨ Análisis completo de datos con estadísticas avanzadas, visualizaciones interactivas e IA para clasificación automática de variables.")

# Variables globales
if 'df' not in st.session_state:
    st.session_state.df = None

# Cargar datos
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.session_state.df = df
        
        # Mostrar información del archivo
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="success-card"><h4>✅ Archivo Cargado</h4><p>' + uploaded_file.name + '</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="info-card"><h4>📦 Dimensiones</h4><p>{df.shape[0]} filas × {df.shape[1]} columnas</p></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="warning-card"><h4>⚠️ Valores Faltantes</h4><p>{df.isnull().sum().sum()} datos</p></div>', unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"❌ Error al cargar el archivo: {e}")
        st.stop()

# Función para detectar tipo de variable
def detectar_tipo_variable(data):
    if data.dtype in ['int64', 'float64']:
        return 'Numérica'
    elif data.dtype == 'object':
        unique_ratio = len(data.unique()) / len(data) if len(data) > 0 else 0
        if unique_ratio < 0.1:
            return 'Categórica'
        else:
            return 'Texto'
    else:
        return 'Otra'

# Función para calcular estadísticas descriptivas
def calcular_estadisticas(data):
    data_clean = data.dropna()
    stats_dict = {
        'Media': data_clean.mean(),
        'Mediana': data_clean.median(),
        'Moda': data_clean.mode()[0] if len(data_clean.mode()) > 0 else 'N/A',
        'Desv. Est.': data_clean.std(),
        'Varianza': data_clean.var(),
        'Mínimo': data_clean.min(),
        'Máximo': data_clean.max(),
        'Rango': data_clean.max() - data_clean.min(),
        'Q1 (25%)': data_clean.quantile(0.25),
        'Q2 (50%)': data_clean.quantile(0.50),
        'Q3 (75%)': data_clean.quantile(0.75),
        'RIQ': data_clean.quantile(0.75) - data_clean.quantile(0.25),
        'Asimetría': skew(data_clean),
        'Curtosis': kurtosis(data_clean),
        'Coef. Variación (%)': (data_clean.std() / data_clean.mean() * 100) if data_clean.mean() != 0 else 0,
        'Error Estándar': data_clean.std() / np.sqrt(len(data_clean))
    }
    return stats_dict

# Contenido principal
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Pestañas principales
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Vista Previa", 
        "📊 Univariado", 
        "🔗 Multivariado",
        "📈 Dashboard",
        "🤖 IA - Clasificación",
        "📉 Comparativas"
    ])
    
    # TAB 1: VISTA PREVIA
    with tab1:
        st.markdown("## 📋 Vista Previa de Datos")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Filas", df.shape[0])
        with col2:
            st.metric("📋 Columnas", df.shape[1])
        with col3:
            st.metric("❌ Valores Faltantes", df.isnull().sum().sum())
        with col4:
            st.metric("🔄 Duplicados", df.duplicated().sum())
        
        st.markdown("### Primeros registros")
        st.dataframe(df.head(15), use_container_width=True, height=400)
        
        # Información de tipos de datos
        st.markdown("### 📊 Tipos de Datos Detectados")
        tipo_datos = pd.DataFrame({
            'Columna': df.columns,
            'Tipo Detectado': [detectar_tipo_variable(df[col]) for col in df.columns],
            'Tipo Python': df.dtypes.values,
            'Valores Únicos': [df[col].nunique() for col in df.columns],
            'Faltantes': [df[col].isnull().sum() for col in df.columns]
        })
        st.dataframe(tipo_datos, use_container_width=True)
        
        # Estadísticas generales
        st.markdown("### 📈 Resumen General")
        col1, col2 = st.columns(2)
        with col1:
            st.write(df.describe())
        with col2:
            st.write(df.info(verbose=False))
    
    # TAB 2: ANÁLISIS UNIVARIADO
    with tab2:
        st.markdown("## 📊 Análisis Univariado Detallado")
        
        # Seleccionar columna numérica
        columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if columnas_numericas:
            col1, col2 = st.columns([2, 1])
            with col1:
                columna_seleccionada = st.selectbox(
                    "📌 Selecciona una variable numérica para analizar",
                    columnas_numericas,
                    key="univariado"
                )
            with col2:
                st.markdown("")
            
            datos = df[columna_seleccionada].dropna()
            
            # Estadísticas
            st.markdown("### 📊 Estadísticas Descriptivas")
            stats_dict = calcular_estadisticas(datos)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📈 Media", f"{stats_dict['Media']:.2f}")
            with col2:
                st.metric("📊 Mediana", f"{stats_dict['Mediana']:.2f}")
            with col3:
                st.metric("📌 Moda", f"{stats_dict['Moda']:.2f}")
            with col4:
                st.metric("🔢 Rango", f"{stats_dict['Rango']:.2f}")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📉 Desv. Est.", f"{stats_dict['Desv. Est.']:.2f}")
            with col2:
                st.metric("📐 Varianza", f"{stats_dict['Varianza']:.2f}")
            with col3:
                st.metric("↗️ Asimetría", f"{stats_dict['Asimetría']:.2f}")
            with col4:
                st.metric("🔔 Curtosis", f"{stats_dict['Curtosis']:.2f}")
            
            # Cuartiles
            st.markdown("### 📊 Análisis de Cuartiles")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Q1 (25%)", f"{stats_dict['Q1 (25%)']:.2f}")
            with col2:
                st.metric("Q2 (50%)", f"{stats_dict['Q2 (50%)']:.2f}")
            with col3:
                st.metric("Q3 (75%)", f"{stats_dict['Q3 (75%)']:.2f}")
            with col4:
                st.metric("RIQ", f"{stats_dict['RIQ']:.2f}")
            
            # Tabla completa
            with st.expander("📋 Ver todas las métricas"):
                stats_df = pd.DataFrame(list(stats_dict.items()), columns=['Métrica', 'Valor'])
                st.dataframe(stats_df, use_container_width=True)
            
            # Gráficos
            st.markdown("### 📊 Visualizaciones")
            col1, col2 = st.columns(2)
            
            with col1:
                # Histograma mejorado
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Histogram(
                    x=datos,
                    nbinsx=35,
                    name='Frecuencia',
                    marker=dict(
                        color='rgba(102, 126, 234, 0.7)',
                        line=dict(color='rgba(102, 126, 234, 1)', width=2)
                    ),
                    opacity=0.75
                ))
                fig_hist.add_vline(
                    x=datos.mean(),
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Media",
                    annotation_position="top right"
                )
                fig_hist.update_layout(
                    title=f"<b>Distribución de {columna_seleccionada}</b>",
                    xaxis_title=columna_seleccionada,
                    yaxis_title="Frecuencia",
                    template='plotly_white',
                    hovermode='x unified',
                    height=400,
                    showlegend=False
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col2:
                # Box plot mejorado
                fig_box = go.Figure()
                fig_box.add_trace(go.Box(
                    y=datos,
                    name=columna_seleccionada,
                    marker=dict(color='rgba(118, 75, 162, 0.7)'),
                    boxmean='sd'
                ))
                fig_box.update_layout(
                    title=f"<b>Box Plot de {columna_seleccionada}</b>",
                    yaxis_title=columna_seleccionada,
                    template='plotly_white',
                    height=400,
                    showlegend=False
                )
                st.plotly_chart(fig_box, use_container_width=True)
            
            # Prueba de normalidad
            st.markdown("### 🔬 Pruebas Estadísticas")
            col1, col2 = st.columns(2)
            
            with col1:
                # Shapiro-Wilk
                if len(datos) <= 5000:
                    stat_shapiro, p_shapiro = shapiro(datos)
                    st.write(f"**🔹 Prueba de Shapiro-Wilk:**")
                    st.write(f"Estadístico: `{stat_shapiro:.6f}`")
                    st.write(f"P-valor: `{p_shapiro:.6f}`")
                    if p_shapiro > 0.05:
                        st.success("✅ Distribución Normal (p > 0.05)")
                    else:
                        st.warning("⚠️ Distribución No Normal (p < 0.05)")
            
            with col2:
                # D'Agostino
                stat_dagostino, p_dagostino = normaltest(datos)
                st.write(f"**🔹 Prueba D'Agostino-Pearson:**")
                st.write(f"Estadístico: `{stat_dagostino:.6f}`")
                st.write(f"P-valor: `{p_dagostino:.6f}`")
                if p_dagostino > 0.05:
                    st.success("✅ Distribución Normal (p > 0.05)")
                else:
                    st.warning("⚠️ Distribución No Normal (p < 0.05)")
            
            # Interpretación
            st.markdown("### 📝 Interpretación")
            col1, col2 = st.columns(2)
            with col1:
                skewness = stats_dict['Asimetría']
                if abs(skewness) < 0.5:
                    sesgo = "aproximadamente simétrica"
                elif skewness > 0:
                    sesgo = "sesgada positivamente (cola derecha)"
                else:
                    sesgo = "sesgada negativamente (cola izquierda)"
                st.info(f"🔹 **Asimetría**: La distribución es {sesgo}")
            
            with col2:
                kurt = stats_dict['Curtosis']
                if abs(kurt) < 0.5:
                    curtosis_tipo = "mesocúrtica (normal)"
                elif kurt > 0:
                    curtosis_tipo = "leptocúrtica (picos puntiagudos)"
                else:
                    curtosis_tipo = "platicúrtica (más plana)"
                st.info(f"🔹 **Curtosis**: La distribución es {curtosis_tipo}")
        else:
            st.warning("⚠️ No hay variables numéricas en el dataset")
    
    # TAB 3: ANÁLISIS MULTIVARIADO
    with tab3:
        st.markdown("## 🔗 Análisis Multivariado Dinámico")
        
        columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(columnas_numericas) >= 2:
            # Matriz de Correlación (siempre visible)
            st.markdown("### 📊 Matriz de Correlación de Pearson")
            correlation = df[columnas_numericas].corr()
            
            # Slider para filtrar correlaciones por intensidad
            col1, col2 = st.columns([3, 1])
            with col1:
                min_corr = st.slider(
                    "Filtrar por intensidad de correlación",
                    -1.0, 1.0, (-1.0, 1.0),
                    step=0.1,
                    key="corr_filter"
                )
            
            # Aplicar filtro a la matriz
            corr_filtrada = correlation.copy()
            mask = (correlation >= min_corr[0]) & (correlation <= min_corr[1])
            corr_filtrada[~mask] = 0
            
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_filtrada.values,
                x=corr_filtrada.columns,
                y=corr_filtrada.columns,
                colorscale='RdBu',
                zmid=0,
                zmin=-1,
                zmax=1,
                text=np.round(correlation.values, 2),
                texttemplate='%{text:.2f}',
                textfont={"size": 10},
                colorbar=dict(title="Correlación"),
                hovertemplate='%{y} vs %{x}<br>Correlación: %{text:.3f}<extra></extra>'
            ))
            fig_corr.update_layout(
                title="<b>Matriz de Correlación de Pearson (Interactiva)</b>",
                height=700,
                xaxis_title="",
                yaxis_title=""
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Información sobre correlaciones fuertes
            st.markdown("### 🔍 Correlaciones Significativas Detectadas")
            
            corr_pares = []
            for i in range(len(correlation.columns)):
                for j in range(i+1, len(correlation.columns)):
                    corr_val = correlation.iloc[i, j]
                    if abs(corr_val) >= 0.5:
                        corr_pares.append({
                            'Variable 1': correlation.columns[i],
                            'Variable 2': correlation.columns[j],
                            'Correlación': corr_val,
                            'Tipo': 'Positiva Fuerte' if corr_val > 0 else 'Negativa Fuerte'
                        })
            
            if corr_pares:
                corr_df = pd.DataFrame(corr_pares).sort_values('Correlación', key=abs, ascending=False)
                st.dataframe(corr_df, use_container_width=True)
            else:
                st.info("ℹ️ No hay correlaciones significativas (≥0.5) entre las variables")
            
            st.markdown("---")
            
            # Selección dinámica de variables
            st.markdown("### 📈 Análisis Detallado de Dos Variables")
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                var1 = st.selectbox(
                    "📌 Variable 1 (Eje X)",
                    columnas_numericas,
                    key="var1_multi"
                )
            
            with col2:
                var2 = st.selectbox(
                    "📌 Variable 2 (Eje Y)",
                    columnas_numericas,
                    index=min(1, len(columnas_numericas)-1),
                    key="var2_multi"
                )
            
            with col3:
                tipo_grafico = st.selectbox(
                    "Tipo de Gráfico",
                    ["Scatter con Tendencia", "Scatter con Densidad", "Hexbin"],
                    key="tipo_graf"
                )
            
            # Calcular correlación
            corr_value = df[var1].corr(df[var2])
            
            # Crear gráfico según selección
            if tipo_grafico == "Scatter con Tendencia":
                fig_scatter = px.scatter(
                    df,
                    x=var1,
                    y=var2,
                    title=f"<b>{var1} vs {var2}</b>",
                    labels={var1: var1, var2: var2},
                    template='plotly_white',
                    hover_data={var1: ':.2f', var2: ':.2f'},
                    opacity=0.6,
                    color_discrete_sequence=['rgba(102, 126, 234, 0.6)']
                )
                
                # Línea de tendencia
                z = np.polyfit(df[var1].dropna(), df[var2].dropna(), 1)
                p = np.poly1d(z)
                x_line = np.linspace(df[var1].min(), df[var1].max(), 100)
                fig_scatter.add_trace(go.Scatter(
                    x=x_line,
                    y=p(x_line),
                    mode='lines',
                    name='Línea de Tendencia',
                    line=dict(color='red', width=3, dash='dash')
                ))
                fig_scatter.update_layout(height=500, hovermode='closest')
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            elif tipo_grafico == "Scatter con Densidad":
                fig_scatter = px.scatter(
                    df,
                    x=var1,
                    y=var2,
                    title=f"<b>{var1} vs {var2} (con Densidad)</b>",
                    marginal_x="histogram",
                    marginal_y="histogram",
                    template='plotly_white',
                    opacity=0.6,
                    color_discrete_sequence=['rgba(102, 126, 234, 0.6)']
                )
                fig_scatter.update_layout(height=600)
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            else:  # Hexbin
                fig_hex = go.Figure()
                fig_hex.add_trace(go.Histogram2d(
                    x=df[var1],
                    y=df[var2],
                    nbinsx=20,
                    nbinsy=20,
                    colorscale='Viridis',
                    name='Densidad'
                ))
                fig_hex.update_layout(
                    title=f"<b>Densidad: {var1} vs {var2}</b>",
                    xaxis_title=var1,
                    yaxis_title=var2,
                    height=500,
                    template='plotly_white'
                )
                st.plotly_chart(fig_hex, use_container_width=True)
            
            # Estadísticas de correlación
            st.markdown("### 📊 Análisis de Correlación")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("🔗 Correlación de Pearson", f"{corr_value:.4f}")
            
            with col2:
                # Interpretación
                if corr_value > 0.7:
                    interpretacion = "✅ Fuerte correlación positiva"
                    color = "green"
                elif corr_value > 0.3:
                    interpretacion = "ℹ️ Correlación positiva moderada"
                    color = "blue"
                elif corr_value > -0.3:
                    interpretacion = "⚠️ Correlación débil"
                    color = "orange"
                elif corr_value > -0.7:
                    interpretacion = "ℹ️ Correlación negativa moderada"
                    color = "blue"
                else:
                    interpretacion = "❌ Fuerte correlación negativa"
                    color = "red"
                
                st.markdown(f"<div style='color:{color}; font-weight:bold;'>{interpretacion}</div>", unsafe_allow_html=True)
            
            with col3:
                # Regresión lineal
                slope, intercept = np.polyfit(df[var1].dropna(), df[var2].dropna(), 1)
                st.markdown(f"📐 **Ecuación**: y = {slope:.4f}x + {intercept:.2f}")
            
            # Estadísticas detalladas
            st.markdown("### 📈 Estadísticas de las Variables Seleccionadas")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**{var1}**")
                stats1 = df[var1].describe()
                st.dataframe(stats1)
            
            with col2:
                st.write(f"**{var2}**")
                stats2 = df[var2].describe()
                st.dataframe(stats2)
            
            # Análisis residual
            st.markdown("### 🔬 Análisis de Residuos")
            
            residuos = df[var2] - (slope * df[var1] + intercept)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_residuos = go.Figure()
                fig_residuos.add_trace(go.Scatter(
                    x=df[var1],
                    y=residuos,
                    mode='markers',
                    marker=dict(
                        color=residuos,
                        colorscale='RdBu',
                        size=8,
                        showscale=True,
                        colorbar=dict(title="Residuos")
                    ),
                    name='Residuos'
                ))
                fig_residuos.add_hline(y=0, line_dash="dash", line_color="red")
                fig_residuos.update_layout(
                    title="<b>Gráfico de Residuos</b>",
                    xaxis_title=var1,
                    yaxis_title="Residuos",
                    height=400,
                    template='plotly_white'
                )
                st.plotly_chart(fig_residuos, use_container_width=True)
            
            with col2:
                fig_hist_residuos = go.Figure()
                fig_hist_residuos.add_trace(go.Histogram(
                    x=residuos,
                    nbinsx=30,
                    marker=dict(color='rgba(102, 126, 234, 0.7)'),
                    name='Residuos'
                ))
                fig_hist_residuos.update_layout(
                    title="<b>Distribución de Residuos</b>",
                    xaxis_title="Residuos",
                    yaxis_title="Frecuencia",
                    height=400,
                    template='plotly_white'
                )
                st.plotly_chart(fig_hist_residuos, use_container_width=True)
            
            # Resumen de bondad de ajuste
            r_squared = 1 - (np.sum(residuos**2) / np.sum((df[var2] - df[var2].mean())**2))
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 R² (Coef. Determinación)", f"{r_squared:.4f}")
            with col2:
                st.metric("📉 Error Estándar de Residuos", f"{residuos.std():.4f}")
            with col3:
                st.metric("📈 Media de Residuos", f"{residuos.mean():.4e}")
        
        else:
            st.warning("⚠️ Se necesitan al menos 2 variables numéricas")
    
    # TAB 4: DASHBOARD INTERACTIVO
    with tab4:
        st.markdown("## 📈 Dashboard Interactivo")
        
        columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if columnas_numericas:
            variables_seleccionadas = st.multiselect(
                "📌 Selecciona variables para comparar",
                columnas_numericas,
                default=columnas_numericas[:min(4, len(columnas_numericas))]
            )
            
            if variables_seleccionadas:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Medias
                    medias = [df[col].mean() for col in variables_seleccionadas]
                    fig_medias = go.Figure(
                        data=go.Bar(
                            x=variables_seleccionadas,
                            y=medias,
                            marker=dict(
                                color=medias,
                                colorscale='Viridis',
                                showscale=True
                            ),
                            text=[f"{m:.2f}" for m in medias],
                            textposition='auto'
                        )
                    )
                    fig_medias.update_layout(
                        title="<b>Comparación de Medias</b>",
                        xaxis_title="Variables",
                        yaxis_title="Media",
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_medias, use_container_width=True)
                
                with col2:
                    # Desviaciones estándar
                    desv_std = [df[col].std() for col in variables_seleccionadas]
                    fig_desv = go.Figure(
                        data=go.Bar(
                            x=variables_seleccionadas,
                            y=desv_std,
                            marker=dict(
                                color=desv_std,
                                colorscale='Plasma',
                                showscale=True
                            ),
                            text=[f"{d:.2f}" for d in desv_std],
                            textposition='auto'
                        )
                    )
                    fig_desv.update_layout(
                        title="<b>Comparación de Desv. Estándar</b>",
                        xaxis_title="Variables",
                        yaxis_title="Desviación Estándar",
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_desv, use_container_width=True)
                
                # Box plots comparativos
                st.markdown("### 📊 Comparación de Distribuciones")
                df_melted = df[variables_seleccionadas].melt(var_name='Variable', value_name='Valor')
                fig_box_comp = px.box(
                    df_melted,
                    x='Variable',
                    y='Valor',
                    color='Variable',
                    title="<b>Box Plots Comparativos</b>",
                    template='plotly_white'
                )
                fig_box_comp.update_layout(height=500)
                st.plotly_chart(fig_box_comp, use_container_width=True)
                
                # Tabla de estadísticas
                st.markdown("### 📋 Resumen Estadístico")
                resumen = df[variables_seleccionadas].describe().T.round(2)
                st.dataframe(resumen, use_container_width=True)
    
    # TAB 5: CLASIFICACIÓN CON IA
    with tab5:
        st.markdown("## 🤖 Clasificación Automática de Variables con IA")
        
        clasificacion_data = []
        for col in df.columns:
            tipo = detectar_tipo_variable(df[col])
            valores_unicos = df[col].nunique()
            valores_faltantes = df[col].isnull().sum()
            porcentaje_faltantes = (valores_faltantes / len(df)) * 100
            
            clasificacion_data.append({
                'Columna': col,
                'Tipo Detectado': tipo,
                'Valores Únicos': valores_unicos,
                'Valores Faltantes': valores_faltantes,
                '% Faltantes': f"{porcentaje_faltantes:.2f}%"
            })
        
        clasificacion_df = pd.DataFrame(clasificacion_data)
        st.dataframe(clasificacion_df, use_container_width=True)
        
        # Gráfico de distribución
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 📊 Distribución por Tipo")
            resumen_tipos = clasificacion_df['Tipo Detectado'].value_counts()
            fig_tipos = go.Figure(
                data=go.Pie(
                    labels=resumen_tipos.index,
                    values=resumen_tipos.values,
                    marker=dict(colors=['#667eea', '#764ba2', '#f93e1d', '#f5a623'])
                )
            )
            fig_tipos.update_layout(title="<b>Tipos de Variables Detectadas</b>", height=400)
            st.plotly_chart(fig_tipos, use_container_width=True)
        
        with col2:
            st.markdown("### 📈 Valores Faltantes por Columna")
            fig_faltantes = px.bar(
                clasificacion_df.sort_values('Valores Faltantes', ascending=False),
                x='Columna',
                y='Valores Faltantes',
                color='Valores Faltantes',
                color_continuous_scale='Reds',
                title="<b>Análisis de Datos Faltantes</b>"
            )
            fig_faltantes.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_faltantes, use_container_width=True)
    
    # TAB 6: COMPARATIVAS AVANZADAS
    with tab6:
        st.markdown("## 📉 Análisis Comparativos Avanzados")
        
        columnas_categoricas = df.select_dtypes(include=['object']).columns.tolist()
        columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if columnas_categoricas and columnas_numericas:
            col1, col2 = st.columns(2)
            
            with col1:
                cat_seleccionada = st.selectbox("Selecciona variable categórica", columnas_categoricas, key="cat1")
            
            with col2:
                num_seleccionada = st.selectbox("Selecciona variable numérica", columnas_numericas, key="num1")
            
            # Violin plot
            fig_violin = px.violin(
                df,
                x=cat_seleccionada,
                y=num_seleccionada,
                color=cat_seleccionada,
                title=f"<b>Distribución de {num_seleccionada} por {cat_seleccionada}</b>",
                template='plotly_white'
            )
            fig_violin.update_layout(height=500)
            st.plotly_chart(fig_violin, use_container_width=True)
            
            # Estadísticas por grupo
            st.markdown("### 📊 Estadísticas Agrupadas")
            stats_por_grupo = df.groupby(cat_seleccionada)[num_seleccionada].agg([
                'count', 'mean', 'std', 'min', 'max', 'median'
            ]).round(2)
            stats_por_grupo.columns = ['Cantidad', 'Media', 'Desv. Est.', 'Mínimo', 'Máximo', 'Mediana']
            st.dataframe(stats_por_grupo, use_container_width=True)
        
        # Análisis de distribución de variables numéricas
        st.markdown("### 📊 Análisis de Distribución de Variables Numéricas")
        
        if columnas_numericas:
            num_para_dist = st.selectbox("Selecciona variable para análisis de distribución", columnas_numericas, key="dist")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                fig_kde = px.histogram(
                    df,
                    x=num_para_dist,
                    marginal='violin',
                    title=f"<b>Distribución con Densidad</b>",
                    nbins=40,
                    template='plotly_white'
                )
                fig_kde.update_layout(height=400)
                st.plotly_chart(fig_kde, use_container_width=True)
            
            with col2:
                # Q-Q Plot
                from scipy.stats import probplot
                fig_qq = go.Figure()
                qq = probplot(df[num_para_dist].dropna(), dist="norm")
                fig_qq.add_scatter(
                    x=qq[0][0],
                    y=qq[0][1],
                    mode='markers',
                    marker=dict(color='rgba(102, 126, 234, 0.6)'),
                    name='Datos'
                )
                fig_qq.add_scatter(
                    x=[qq[0][0].min(), qq[0][0].max()],
                    y=[qq[1][0] + qq[1][1] * qq[0][0].min(), qq[1][0] + qq[1][1] * qq[0][0].max()],
                    mode='lines',
                    line=dict(color='red', dash='dash'),
                    name='Línea Normal'
                )
                fig_qq.update_layout(
                    title="<b>Q-Q Plot (Normalidad)</b>",
                    xaxis_title="Cuantiles Teóricos",
                    yaxis_title="Cuantiles Muestrales",
                    height=400,
                    template='plotly_white'
                )
                st.plotly_chart(fig_qq, use_container_width=True)
            
            with col3:
                # Cumulative distribution
                sorted_data = np.sort(df[num_para_dist].dropna())
                fig_cdf = go.Figure()
                fig_cdf.add_trace(go.Scatter(
                    x=sorted_data,
                    y=np.arange(1, len(sorted_data) + 1) / len(sorted_data),
                    mode='lines',
                    line=dict(color='rgba(102, 126, 234, 0.8)', width=3),
                    fill='tozeroy',
                    name='CDF'
                ))
                fig_cdf.update_layout(
                    title="<b>Función de Distribución Acumulada</b>",
                    xaxis_title=num_para_dist,
                    yaxis_title="Probabilidad Acumulada",
                    height=400,
                    template='plotly_white'
                )
                st.plotly_chart(fig_cdf, use_container_width=True)

else:
    # Página de inicio mejorada
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="info-card"><h3>👋 ¡Bienvenido!</h3><p>Por favor, carga un archivo CSV o Excel en la barra lateral para comenzar el análisis.</p></div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="success-card"><h3>✨ Características</h3><ul style="color:white;"><li>Análisis estadístico completo</li><li>Visualizaciones interactivas</li><li>Clasificación automática con IA</li><li>Pruebas de normalidad</li></ul></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    with st.expander("📚 Guía Completa de Uso", expanded=True):
        st.markdown("""
        ### 📊 Análisis Estadístico Avanzado con IA
        
        #### 🎯 Módulos Disponibles:
        
        **1. 📋 Vista Previa**
        - Información general del dataset
        - Tipos de datos detectados automáticamente
        - Estadísticas descriptivas generales
        - Identificación de valores faltantes y duplicados
        
        **2. 📊 Análisis Univariado**
        - Estadísticas descriptivas completas
        - Media, Mediana, Moda
        - Desviación Estándar, Varianza, Cuartiles
        - Percentiles y Rango Intercuartílico (RIQ)
        - Histogramas y Box Plots interactivos
        - Pruebas de Normalidad (Shapiro-Wilk, D'Agostino)
        - Análisis de Asimetría y Curtosis
        
        **3. 🔗 Análisis Multivariado**
        - Matriz de Correlación de Pearson
        - Gráficos de Dispersión con líneas de tendencia
        - Análisis de relaciones entre variables
        - Interpretación automática de correlaciones
        
        **4. 📈 Dashboard Interactivo**
        - Selección múltiple de variables
        - Comparación visual de medias
        - Comparación de desviaciones estándar
        - Box plots comparativos
        - Resumen estadístico general
        
        **5. 🤖 IA - Clasificación de Variables**
        - Detección automática: Numérica, Categórica, Texto
        - Análisis de valores únicos
        - Identificación de datos faltantes
        - Gráficos de distribución por tipo
        
        **6. 📉 Análisis Comparativos Avanzados**
        - Violin plots por categorías
        - Estadísticas agrupadas
        - Q-Q Plots para normalidad
        - Función de Distribución Acumulada (CDF)
        
        #### 📁 Formatos Soportados
        - CSV (.csv)
        - Excel (.xlsx, .xls)
        
        #### 📈 Métricas Calculadas
        - **Tendencia Central**: Media, Mediana, Moda
        - **Dispersión**: Desviación Estándar, Varianza, Rango
        - **Posición**: Cuartiles, Percentiles, Rango Intercuartílico
        - **Forma**: Asimetría (Skewness), Curtosis (Kurtosis)
        - **Correlación**: Pearson, Spearman
        - **Validación**: Pruebas de Normalidad, p-valores
        
        #### 🚀 Cómo Empezar
        1. Haz clic en "Browse files" en la barra lateral
        2. Selecciona tu archivo CSV o Excel
        3. La app cargará automáticamente
        4. Navega por las pestañas para explorar tus datos
        5. Interactúa con los gráficos (zoom, hover, etc.)
        
        #### 💡 Consejos
        - Usa el análisis univariado para entender cada variable
        - Revisa la matriz de correlación para encontrar relaciones
        - Consulta las pruebas de normalidad antes de usar estadística paramétrica
        - Explora el Dashboard para obtener una visión general rápida
        """)