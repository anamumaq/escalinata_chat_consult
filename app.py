import os
import re
import pandas as pd
import streamlit as st
from langchain_groq import ChatGroq
from sqlalchemy import create_engine, text

# 1. Configuración de la página
st.set_page_config(
    page_title="Consulta sobre pedidos — Escalinata",
    page_icon="☕",
    layout="wide",
)

# 2. Carga de credenciales desde Streamlit Secrets
# Se configuran en el archivo .streamlit/secrets.toml
try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    DATABASE_URL = st.secrets["DATABASE_URL"]
except Exception:
    st.error(
        "Falta configurar el archivo `.streamlit/secrets.toml` con GROQ_API_KEY y DATABASE_URL"
    )
    st.stop()


# 3. Inicialización con caché para optimizar rendimiento
@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL)


@st.cache_resource
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def limpiar_sql(texto: str) -> str:
    """Elimina etiquetas markdown de bloques de código si el LLM las incluye."""
    return re.sub(r"```sql|```", "", texto).strip()


# Prompt optimizado para PostgreSQL y la tabla de pedidos
PROMPT = """Eres un experto en PostgreSQL. Solo vas a realizar consultas a la tabla 'pedidos'.

Estructura de la tabla 'pedidos':
- estado (TEXT)
- codigo (TEXT)
- mesa (TEXT)
- mozo (TEXT)
- observaciones (TEXT)
- unidad (TEXT)
- producto (TEXT)
- cantidad (NUMERIC)
- precio_unitario (NUMERIC)
- total (NUMERIC)
- f_pedido (DATE/TEXT)
- h_pedido (TIME/TEXT)
- f_eliminacion (DATE/TEXT)
- h_eliminacion (TIME/TEXT)

REGLAS DE DIALECTO POSTGRESQL (MUY IMPORTANTE):
1. Para filtrar pedidos válidos: f_eliminacion IS NULL
2. No uses nunca Delete ni Update ni Insert ni Drop ni Alter ni Truncate
3. Devuelve ÚNICAMENTE la consulta SQL (solo SELECT), sin explicaciones y sin bloques ```.

Pregunta: {pregunta}
SQL:"""

# --- BARRA LATERAL (Instrucciones e Info) ---
with st.sidebar:
    st.header("☕ Asistente de Ventas")
    st.markdown("---")

    st.subheader("📌 Instrucciones")
    st.markdown(
        """
    1. Escribe tu pregunta sobre los pedidos en lenguaje natural.
    2. Presiona **Enter** o haz clic en **Consultar**.
    3. Revisa la tabla de resultados en el panel principal.
    4. Si deseas verificar la consulta interna, despliega la sección **Ver código SQL**.
    """
    )

    st.markdown("---")
    st.subheader("💡 Ejemplos de preguntas")
    st.markdown(
        """
    - *¿Cuáles son los 5 productos más vendidos y sus cantidades?*
    - *¿Cuánto se vendió en total agrupado por mes?*
    - *¿Qué productos se vendieron más los días viernes?*
    """
    )

# --- PANEL PRINCIPAL ---
st.title("Preguntas a la Tabla de Pedidos")
st.caption(
    "Haz preguntas de negocio sobre las comandas y ventas (no te excedas tampoco)"
)

# 1. Definir la función para limpiar el texto en session_state
def borrar_pregunta():
    st.session_state["pregunta_input"] = ""

# 2. Crear 2 columnas: una para la pregunta (más ancha) y otra para el botón de borrar
col_input, col_boton = st.columns([5, 1])

with col_input:
    pregunta = st.text_input(
        "Escribe tu pregunta aquí:",
        placeholder="Ej: ¿Cuáles son los 10 productos con mayor monto acumulado?",
        key="pregunta_input" # Se conecta directamente al session_state
    )

with col_boton:
    # Alineación vertical para el botón
    st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
    st.button("Borrar", on_click=borrar_pregunta, use_container_width=True)

# 3. Procesar la consulta solo si hay una pregunta escrita
if pregunta:
    llm = get_llm()
    engine = get_engine()

    with st.spinner("Pensanding en SQL..."):
        try:
            # 1. Generar SQL con Groq
            respuesta = llm.invoke(PROMPT.format(pregunta=pregunta))
            sql_query = limpiar_sql(respuesta.content)

            # Validar que sea un SELECT
            if not sql_query.lower().lstrip().startswith("select"):
                st.error("Solo se permiten consultas SELECT.")
            else:
                # 2. Ejecutar SQL en Supabase
                with engine.connect() as conn:
                    df = pd.read_sql(text(sql_query), conn)

                # 3. Mostrar la Respuesta Principal (Los datos)
                st.markdown("### Resultado de la Consulta")

                if df.empty:
                    st.info(
                        "No se encontraron registros para esta consulta."
                    )
                else:
                    # Mostrar métrica rápida si hay pocas columnas numéricas
                    # st.metric(label="Total de filas obtenidas", value=len(df))

                    # Tabla interactiva con Pandas / Streamlit
                    st.dataframe(df, use_container_width=True)

                # 4. Sección desplegable oculta para ver el SQL generado
                with st.expander("🛠️ Ver consulta SQL generada (Oculto)", expanded=False):
                    st.code(sql_query, language="sql")

        except Exception as e:
            st.error(f"Error al ejecutar la consulta: {e}")
            with st.expander("🛠️ Ver detalles del error y SQL"):
                st.code(
                    sql_query if "sql_query" in locals() else "No generado",
                    language="sql",
                )