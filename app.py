import os
import re
import pandas as pd
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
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
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)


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


PROMPT_RESUMEN = PromptTemplate.from_template(
    """
Responde la pregunta usando SOLO los resultados SQL.

Pregunta: {pregunta}
Datos:
{resultados}

Reglas:
1. Sé extremadamente breve y directo. Sin saludos, introducciones ni conclusiones.
2. Si los datos están vacíos o no hay registros, responde únicamente: "Sin datos."
3. Presenta cifras/métricas clave directamente.
4. Solo analiza consultas SELECT.
"""
)

def preguntar_a_bd(pregunta: str):
    llm = get_llm()

    print(f"Pregunta: {pregunta}\n")
    print("Pensanding de texto a SQL...")

    # Generar la consulta SQL con el LLM
    respuesta_sql = llm.invoke(PROMPT.format(pregunta=pregunta))
    sql = limpiar_sql(respuesta_sql.content)

    print(f"\nSQL Generado:\n{sql}\n")

    # Validación básica de seguridad
    if not sql.lower().lstrip().startswith("select"):
        print("Error: Por seguridad solo se permiten consultas SELECT.")
        return "No se pudo realizar la consulta por políticas de seguridad."

    # Ejecutar la consulta en la base de datos
    try:
        with engine.connect() as connection:
            df = pd.read_sql(text(sql), connection)
    except Exception as e:
        print(f"Error en la consulta: {e}")
        return f"Error al consultar la base de datos: {e}"

    # Si la consulta no devuelve datos
    if df.empty:
        print("Sin resultados")
        return "No se encontraron datos para la consulta."


    resultados_texto = df.to_markdown(index=False)
    #resultados_texto = df.to_csv(index=False, sep="|")  # menos tokens pero no sirve pa listas

    print("Pensanding de SQL a texto...")

    # Llamada al LLM para generar el resumen final
    respuesta_final = llm.invoke(
        PROMPT_RESUMEN.format(
            pregunta=pregunta, sql=sql, resultados=resultados_texto
        )
    )

    return respuesta_final.content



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
            respuesta_texto, sql_generado = preguntar_a_bd(pregunta)
            st.markdown("### Resultado de la Consulta")
            st.write(respuesta_texto)
            # 4. Sección desplegable oculta para ver el SQL generado
            with st.expander("🛠️ Ver consulta SQL generada (Oculto)", expanded=False):
                st.code(sql_generado, language="sql")

        except Exception as e:
            st.error(f"Error al ejecutar la consulta: {e}")
            with st.expander("🛠️ Ver detalles del error y SQL"):
                st.code(
                    sql_generado if "sql_generado" in locals() else "No generado",
                    language="sql",
                )