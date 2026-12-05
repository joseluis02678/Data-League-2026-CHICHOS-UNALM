"""
A Tiempo · MVP para la entidad financiera (Data League 2026, Reto 1)
Le dice al asesor a quién llamar este mes, por qué, y cuántos desembolsos esperar.

Correr:  streamlit run app.py
Datos:   ./datos/cartera_puntuada.csv y ./datos/validacion_agosto.csv (los genera preparar_datos.py)
"""
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="A Tiempo", page_icon="⏰", layout="wide")
DATOS = Path(__file__).resolve().parent.parent / "datos"


# ---------------------------------------------------------------- datos
@st.cache_data
def cargar_cartera(archivo=None):
    base = pd.read_csv(DATOS / "cartera_puntuada.csv")
    if archivo is None:
        return base
    nuevo = pd.read_csv(archivo)
    if {"ID_REGISTRO", "PROBABILIDAD"} - set(nuevo.columns):
        raise ValueError("El archivo debe tener las columnas ID_REGISTRO y PROBABILIDAD")
    if "MOTIVO_1" in nuevo.columns:          # corte completo ya preparado
        return nuevo
    # solo probabilidades nuevas: se reutilizan motivos y campos del corte actual
    return base.drop(columns="PROBABILIDAD").merge(nuevo[["ID_REGISTRO", "PROBABILIDAD"]], on="ID_REGISTRO")


@st.cache_data
def cargar_validacion():
    v = pd.read_csv(DATOS / "validacion_agosto.csv")
    rng = np.random.default_rng(0)
    v["REGLA"] = v["NROENT_DIR_CONSUMO_RCC_3M"] + rng.random(len(v)) * 1e-3   # mejor regla simple, desempate al azar
    return v


def captura(df, col, pct):
    """% de los que sí tomaron crédito que caen en el top pct% según col."""
    n = int(len(df) * pct / 100)
    top = df.nlargest(n, col)
    return top.TARGET.sum() / df.TARGET.sum(), top.TARGET.mean()


def enmascarar(i):
    return f"{i[:4]}•••{i[-3:]}"


def mensaje_sugerido(fila):
    motivos = " ".join(str(fila.get(f"MOTIVO_{k}", "")) for k in (1, 2, 3)).lower()
    if "pagó" in motivos or "amortizó" in motivos or "le quedan" in motivos:
        gancho = "como ya está por terminar de pagar su crédito, tiene disponible"
    elif "entidades" in motivos or "solo" in motivos:
        gancho = "para que ordene sus deudas en un solo lugar, tiene disponible"
    elif "tarjeta" in motivos:
        gancho = "para que no dependa de la tarjeta, tiene disponible"
    else:
        gancho = "por ser cliente con buen historial, tiene disponible"
    return (f"Hola, le saludamos de su entidad. {gancho.capitalize()} un crédito de consumo con tasa "
            f"preferente. ¿Le parece si conversamos hoy unos minutos para ver el monto y plazo que le acomoda?")


# ---------------------------------------------------------------- barra lateral
st.sidebar.title("⏰ A Tiempo")
st.sidebar.caption("Corte: septiembre 2025 → ofertas de octubre 2025")

subida = st.sidebar.file_uploader("Cargar nuevo corte mensual (CSV)", type="csv",
                                  help="CSV con ID_REGISTRO y PROBABILIDAD, o la salida completa de preparar_datos.py")
try:
    cartera = cargar_cartera(subida)
except Exception as e:
    st.sidebar.error(f"No se pudo leer el archivo: {e}")
    cartera = cargar_cartera()
st.sidebar.caption(f"{len(cartera):,} clientes en el corte")

SEGMENTOS = {
    "Toda la cartera": lambda d: d.index == d.index,
    "Multientidad (2+ entidades)": lambda d: d.NROENT_TOT_RCC >= 2,
    "Una sola entidad": lambda d: d.NROENT_TOT_RCC == 1,
    "La entidad tiene ≤33% de su deuda": lambda d: d.SOW_ENT <= 33,
    "Crédito por terminar (≥75% pagado)": lambda d: d.AVANCE_CUO_TOT >= 75,
}
segmento = st.sidebar.selectbox("Segmento", list(SEGMENTOS))
pct = st.sidebar.slider("¿A qué % del segmento llamamos?", 5, 50, 20, step=5)

st.sidebar.markdown("**Uso responsable**")
solo_normal = st.sidebar.checkbox("Solo calificación Normal (12 meses)", True)
sin_atraso = st.sidebar.checkbox("Sin atraso actual", True)
modo_demo = st.sidebar.checkbox("Enmascarar IDs (modo demo)", True)
st.sidebar.info("El modelo no usa género, edad ni estado civil para explicar. "
                "A Tiempo decide a quién ofrecer; la aprobación del crédito la decide Riesgos.")

# filtros
d = cartera[SEGMENTOS[segmento](cartera)].copy()
if solo_normal:
    d = d[d.PEOR_CALIFICACION_RCC_ULT12M.astype(str).str.contains("NORMAL")]
if sin_atraso:
    d = d[d.PEOR_ATRASO_RCC.fillna(0) == 0]
d = d.sort_values("PROBABILIDAD", ascending=False).reset_index(drop=True)
n_llamar = max(1, int(len(d) * pct / 100))
lista = d.head(n_llamar).copy()
lista.insert(0, "PRIORIDAD", np.arange(1, len(lista) + 1))

if "estado" not in st.session_state:
    st.session_state.estado = {}

# ---------------------------------------------------------------- encabezado
st.title("¿A quién llamo este mes?")
st.caption("Lista priorizada por probabilidad de tomar un crédito de consumo el próximo mes, con el motivo de cada cliente.")

tab1, tab2, tab3, tab4 = st.tabs(["📞 Mi lista de llamadas", "📈 Planificar campaña", "💬 Asistente", "🧪 Cómo funciona"])

# ---------------------------------------------------------------- 1. lista del asesor
with tab1:
    esperados = lista.PROBABILIDAD.sum()
    tasa_prom = d.PROBABILIDAD.mean() if len(d) else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes a llamar", f"{len(lista):,}", f"{pct}% del segmento", delta_color="off")
    c2.metric("Desembolsos esperados", f"≈ {esperados:,.0f}",
              f"{esperados / max(tasa_prom * len(lista), 1):.1f}× vs llamar al azar")
    c3.metric("Tasa de éxito esperada", f"{lista.PROBABILIDAD.mean():.0%}", f"promedio del segmento {tasa_prom:.0%}",
              delta_color="off")
    llamados = sum(1 for v in st.session_state.estado.values() if v != "Por llamar")
    c4.metric("Avance de hoy", f"{llamados} gestionados", f"{sum(v == 'Aceptó' for v in st.session_state.estado.values())} aceptaron")

    izq, der = st.columns([1.6, 1])
    
    with izq:
        vista = lista.head(500).copy()
        vista["CLIENTE"] = vista.ID_REGISTRO.map(enmascarar) if modo_demo else vista.ID_REGISTRO
        vista["ESTADO"] = vista.ID_REGISTRO.map(lambda i: st.session_state.estado.get(i, "Por llamar"))
        
        st.dataframe(
            vista[["PRIORIDAD", "CLIENTE", "PROBABILIDAD", "MOTIVO_1", "ESTADO"]],
            column_config={
                "PRIORIDAD": st.column_config.NumberColumn("#", width="small"),
                "CLIENTE": "Cliente",
                "PROBABILIDAD": st.column_config.ProgressColumn("Probabilidad", format="percent", min_value=0, max_value=1),
                "MOTIVO_1": "Motivo principal",
                "ESTADO": "Estado",
            },
            hide_index=True, use_container_width=True, height=420,
        )
        st.caption(f"Mostrando los primeros {len(vista):,} de {len(lista):,}.")
        
        exp = lista[["PRIORIDAD", "ID_REGISTRO", "PROBABILIDAD", "MOTIVO_1", "MOTIVO_2", "MOTIVO_3"]].copy()
        exp["ESTADO"] = exp.ID_REGISTRO.map(lambda i: st.session_state.estado.get(i, "Por llamar"))
        st.download_button("⬇ Descargar lista completa (CSV para CRM)", exp.to_csv(index=False).encode("utf-8"),
                           "a_tiempo_lista_llamadas.csv", "text/csv")

    with der:
        if len(vista) == 0:
            st.warning("No hay clientes con estos filtros.")
        else:
            @st.fragment
            def panel_gestion(df_vista):
                opciones = [f"#{r.PRIORIDAD} · {r.CLIENTE} ({r.PROBABILIDAD:.0%})" for _, r in df_vista.iterrows()]
                idx_cli = st.selectbox(
                    "Seleccionar cliente:",
                    range(len(df_vista)),
                    format_func=lambda i: opciones[i],
                    key="selector_cliente_frag",
                )
                f = df_vista.iloc[idx_cli]
                
                with st.container(border=True):
                    st.subheader(f"Cliente {f.CLIENTE}")
                    st.metric("Probabilidad de éxito", f"{f.PROBABILIDAD:.0%}")
                    
                    antiguedad_anios = f.get("ANTIGUEDAD_PRIMER_DESEM_ENT", 0) / 12
                    calif = str(f.get("PEOR_CALIFICACION_RCC_ULT12M", "NORMAL")).split('.')[-1].capitalize()
                    
                    st.caption(f"Prioridad #{f.PRIORIDAD} · {int(f.NROENT_TOT_RCC)} entidades · "
                               f"{antiguedad_anios:.0f} años en entidad · Calificación {calif}")
                    
                    st.markdown("**¿Por qué llamarlo?**")
                    for k in (1, 2, 3):
                        m = f.get(f"MOTIVO_{k}")
                        if isinstance(m, str) and m:
                            st.markdown(f"✔ {m}")
                            
                    st.markdown("**Mensaje sugerido (WhatsApp / Llamada)**")
                    st.info(mensaje_sugerido(f))
                    
                    estado_actual = st.session_state.estado.get(f.ID_REGISTRO, "Por llamar")
                    st.markdown(f"**Estado actual:** `{estado_actual}`")
                    
                    b1, b2, b3 = st.columns(3)
                    if b1.button("📞 Llamado", key=f"llamado_{f.ID_REGISTRO}", use_container_width=True):
                        st.session_state.estado[f.ID_REGISTRO] = "Llamado"
                        st.rerun()
                    if b2.button("✅ Aceptó", key=f"acepto_{f.ID_REGISTRO}", use_container_width=True):
                        st.session_state.estado[f.ID_REGISTRO] = "Aceptó"
                        st.rerun()
                    if b3.button("❌ No interesa", key=f"no_{f.ID_REGISTRO}", use_container_width=True):
                        st.session_state.estado[f.ID_REGISTRO] = "No interesado"
                        st.rerun()

            panel_gestion(vista)

# ---------------------------------------------------------------- 2. planificar campaña
with tab2:
    st.subheader("¿Cuánto rinde la campaña frente a no usar modelo?")
    st.caption("Validación limpia: modelo entrenado con mayo–junio y evaluado en agosto 2025 con clientes distintos (sin fuga).")
    v = cargar_validacion()
    pcts = list(range(5, 101, 5))
    curva = pd.DataFrame({
        "% de cartera llamada": pcts * 3,
        "% capturado de los que toman crédito": [p for p in pcts] +
            [captura(v, "REGLA", p)[0] * 100 for p in pcts] + [captura(v, "PROB_MODELO", p)[0] * 100 for p in pcts],
        "Estrategia": ["Al azar"] * len(pcts) + ["Regla simple (más entidades con consumo)"] * len(pcts) + ["A Tiempo"] * len(pcts),
    })
    graf = alt.Chart(curva).mark_line(point=True).encode(
        x="% de cartera llamada:Q", y="% capturado de los que toman crédito:Q",
        color=alt.Color("Estrategia:N", scale=alt.Scale(domain=["A Tiempo", "Regla simple (más entidades con consumo)", "Al azar"],
                                                       range=["#ff4b4b", "#f2a33a", "#9aa0a6"])),
        tooltip=["Estrategia", "% de cartera llamada", alt.Tooltip("% capturado de los que toman crédito:Q", format=".1f")],
    )
    regla_pct = alt.Chart(pd.DataFrame({"x": [pct]})).mark_rule(strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="% de cartera llamada"))
    st.altair_chart(graf + regla_pct, use_container_width=True)

    cap_m, tasa_m = captura(v, "PROB_MODELO", pct)
    cap_r, tasa_r = captura(v, "REGLA", pct)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Captura llamando al {pct}%", f"{cap_m:.0%}", f"{(cap_m - pct / 100) * 100:+.0f} pts vs azar")
    k2.metric("Regla simple", f"{cap_r:.0%}", f"A Tiempo {(cap_m - cap_r) * 100:+.0f} pts", delta_color="off")
    k3.metric("Éxito por llamada", f"{tasa_m:.0%}", f"{tasa_m / v.TARGET.mean():.1f}× el promedio ({v.TARGET.mean():.0%})")
    k4.metric("Llamadas por desembolso", f"{1 / tasa_m:.1f}", f"al azar {1 / v.TARGET.mean():.1f}", delta_color="inverse")

    st.markdown("**¿Cuántos esperar?** En agosto el modelo estimó "
                f"**{v.PROB_MODELO.sum():,.0f}** desembolsos y hubo **{v.TARGET.sum():,.0f}** "
                f"(diferencia {abs(v.PROB_MODELO.sum() / v.TARGET.sum() - 1):.0%}). Sirve para fijar metas y planificar liquidez.")

    st.divider()
    st.subheader("Rentabilidad de la campaña de octubre")
    a, b = st.columns(2)
    costo = a.number_input("Costo por contacto (S/)", 0.0, 100.0, 3.0, 0.5)
    margen = b.number_input("Margen esperado por desembolso (S/)", 0.0, 10000.0, 400.0, 50.0)
    esp = lista.PROBABILIDAD.sum()
    azar = d.PROBABILIDAD.mean() * len(lista)
    r1, r2, r3 = st.columns(3)
    r1.metric("Desembolsos esperados", f"{esp:,.0f}", f"+{esp - azar:,.0f} vs azar")
    r2.metric("Costo de la campaña", f"S/ {costo * len(lista):,.0f}")
    r3.metric("Beneficio neto esperado", f"S/ {esp * margen - costo * len(lista):,.0f}",
              f"S/ {(esp - azar) * margen:+,.0f} vs azar")

    st.divider()
    st.subheader("Revisión de equidad")
    st.caption("¿El modelo elige de forma muy distinta por género o edad? (estas variables no se muestran al asesor)")
    d2 = d.copy()
    d2["SELECCIONADO"] = d2.index < n_llamar
    d2["TRAMO_EDAD"] = pd.cut(d2.EDAD, [0, 29, 44, 59, 200], labels=["<30", "30–44", "45–59", "60+"])
    e1, e2 = st.columns(2)
    e1.dataframe(d2.groupby("GENERO").SELECCIONADO.mean().map("{:.0%}".format).rename("% seleccionado"))
    e2.dataframe(d2.groupby("TRAMO_EDAD", observed=True).SELECCIONADO.mean().map("{:.0%}".format).rename("% seleccionado"))

# ---------------------------------------------------------------- 3. asistente (funciona sin internet)
with tab3:
    st.subheader("Pregúntale a tu cartera")
    st.caption("Asistente local: responde sobre la lista filtrada sin enviar datos de clientes fuera de la entidad.")
    sugeridas = ["¿A quién llamo primero?", "¿Cuántos desembolsos espero este mes?",
                 "¿Quiénes están por terminar su crédito?", "¿Quiénes tienen deuda en 3 o más entidades?",
                 "¿Cuáles son los motivos más comunes?"]
    cols = st.columns(len(sugeridas))
    for c, q in zip(cols, sugeridas):
        if c.button(q, use_container_width=True):
            st.session_state.pregunta = q
    pregunta = st.text_input("Escribe tu pregunta", key="pregunta")

    def responder(q):
        q = q.lower()
        top_n = int(m.group(1)) if (m := re.search(r"(\d+)\s*(clientes|primeros)?", q)) and "entidades" not in q else 10
        base = lista
        if "terminar" in q or "vence" in q or "pagad" in q:
            base = lista[lista.AVANCE_CUO_TOT >= 75]
            txt = f"Hay **{len(base):,}** clientes en tu lista con 75% o más de su crédito pagado. Los primeros:"
        elif "entidades" in q or "multientidad" in q:
            k = int(m.group(1)) if (m := re.search(r"(\d+)", q)) else 3
            base = lista[lista.NROENT_TOT_RCC >= k]
            txt = f"Hay **{len(base):,}** clientes en tu lista con deuda en {k} o más entidades. Los primeros:"
        elif "cuánt" in q or "cuant" in q or "espero" in q:
            return (f"Si llamas a los **{len(lista):,}** clientes de tu lista, se esperan "
                    f"**≈ {lista.PROBABILIDAD.sum():,.0f} desembolsos** (éxito promedio {lista.PROBABILIDAD.mean():.0%})."), None
        elif "motivo" in q:
            mot = lista.MOTIVO_1.str.replace(r"S/ [\d,]+|\d[\d,.]*%?", "N", regex=True).value_counts().head(5)
            return "Motivos principales más frecuentes en tu lista:\n\n" + "\n".join(
                f"- {k.replace('N', '…')}: {v:,} clientes" for k, v in mot.items()), None
        else:
            txt = f"Estos son tus **{top_n}** clientes con mayor probabilidad este mes:"
        t = base.head(top_n)[["PRIORIDAD", "ID_REGISTRO", "PROBABILIDAD", "MOTIVO_1"]].copy()
        if modo_demo:
            t["ID_REGISTRO"] = t.ID_REGISTRO.map(enmascarar)
        t["PROBABILIDAD"] = t.PROBABILIDAD.map("{:.0%}".format)
        return txt, t

    if pregunta:
        with st.chat_message("assistant", avatar="⏰"):
            txt, tabla = responder(pregunta)
            st.markdown(txt)
            if tabla is not None:
                st.dataframe(tabla, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- 4. cómo funciona
with tab4:
    st.subheader("Predice, explica, actúa")
    st.markdown("""
1. **Predice:** probabilidad de que cada cliente desembolse un crédito de consumo el próximo mes, en cualquier entidad (ensamble de gradient boosting, ROC AUC ≈ 0.72 en Kaggle).
2. **Explica:** los 3 motivos de cada cliente salen de las contribuciones SHAP de un LightGBM explicativo, traducidas a lenguaje simple. Nunca se usan género, edad ni estado civil como motivo.
3. **Actúa:** lista priorizada, mensaje sugerido, registro de la gestión y exportación al CRM.

**Validación sin fuga.** Los mismos clientes se repiten entre meses. Si se entrena con julio y se evalúa agosto, el AUC sube a ≈ 0.80 porque el modelo memoriza clientes. Por eso entrenamos con mayo–junio y evaluamos en agosto: ≈ 0.72, igual que el ranking público.

**Escalabilidad.**
- Cada mes llega el corte RCC: `python preparar_datos.py` reentrena y puntúa (68 mil clientes en segundos) y se sube aquí el nuevo CSV.
- La lista se exporta al CRM o al canal de WhatsApp del asesor; puede correr en un servidor interno de la entidad (Docker) y leer de su base de datos.
- Con la columna de agencia o asesor (no viene en la base del reto) la lista se reparte por asesor.

**Límites.** Es un modelo de propensión, no de riesgo. Julio tuvo una tasa atípica (28%). El modelo no ve préstamos informales.
""")
