"""
A Tiempo · Preparación de datos para la app (correr una vez por corte mensual).

Genera en ./datos:
  - cartera_puntuada.csv : probabilidad del modelo final (envío elegido) + 3 motivos por cliente + campos para filtros
  - validacion_agosto.csv: probabilidad y TARGET real de agosto (modelo entrenado may-jun, validación limpia)

Uso:
  python preparar_datos.py --entrenamiento entrenamiento.csv --prueba prueba.csv --envio envio_B_historial_leve.csv
"""
import argparse, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score

NO_MOTIVO = {"GENERO", "EDAD", "ESTADO_CIVIL", "NIVEL_EDUCATIVO", "TIPO_VIVIENDA"}  # nunca se usan como motivo

def texto_motivo(col, v):
    """Convierte la variable que más empuja la probabilidad en una frase para el asesor."""
    if pd.isna(v):
        return None
    f = {
        "AVANCE_CUO_TOT": lambda v: f"Ya pagó {v:.0f}% de las cuotas de su crédito",
        "AVANCE_MONTO_MAX": lambda v: f"Ya amortizó {v:.0f}% del monto de su crédito",
        "MESES_PENDIENTES_MAX": lambda v: f"Le quedan {v:.0f} meses de crédito",
        "NRO_CUO_PAG_MIN": lambda v: f"Ha pagado {v:.0f} cuotas de su crédito actual",
        "MESES_VIG_CREORI_MIN": lambda v: f"Su crédito tiene {v:.0f} meses de vigencia",
        "NROENT_TOT_RCC": lambda v: f"Tiene deuda en {v:.0f} entidades",
        "NROENT_DIR_CONSUMO_RCC_3M": lambda v: f"Tiene crédito de consumo en {v:.0f} entidades",
        "NROENT_USO_TARJ_RCC": lambda v: f"Usa tarjeta en {v:.0f} entidades",
        "MTOUSO_TARJETA_RCC": lambda v: f"Usa S/ {v:,.0f} en tarjetas",
        "SOW_ENT": lambda v: f"La entidad tiene solo {v:.0f}% de su deuda",
        "SALDO_CMAC_ENTRE_SALDOTOT": lambda v: f"{v:.0f}% de su deuda está en cajas municipales",
        "SALDO_CMAC_ENTRE_SALDOTOT_3M": lambda v: f"{v:.0f}% de su deuda (3 meses) está en cajas",
        "NRO_DESEMBOLSOS_ENT_ULT60M": lambda v: f"Tomó {v:.0f} créditos con la entidad en 5 años",
        "NRO_PRODUCTOS_ENT_ULTTOTAL": lambda v: f"Ha tenido {v:.0f} productos con la entidad",
        "NRO_CREDITOS_ACTUAL_ENT": lambda v: f"Tiene {v:.0f} crédito(s) vigentes con la entidad",
        "ANTIGUEDAD_PRIMER_DESEM_ENT": lambda v: f"Es cliente hace {v/12:.0f} años",
        "NRO_MESES_ACTIVO_ENT_ULT60M": lambda v: f"Activo {v:.0f} de los últimos 60 meses",
        "ANTIGÜEDAD_SF": lambda v: f"{v/12:.0f} años en el sistema financiero",
        "SALDO_VIGENTE": lambda v: f"Saldo pendiente de S/ {v:,.0f}",
        "SALCAP_TOT_RCC": lambda v: f"Deuda total en el sistema de S/ {v:,.0f}",
        "SALDO_CONSUMO_PROM_RCC_ULT3M": lambda v: f"Deuda de consumo promedio S/ {v:,.0f}",
        "SALDO_CONVENIO_PROM_RCC_ULT12M": lambda v: f"Deuda por convenio S/ {v:,.0f}",
        "RATIOSALDO_RCC_3M": lambda v: f"Su deuda cambió a {v:.0f}% en 3 meses",
        "TASA_MIN_ENT": lambda v: f"Su tasa más baja con la entidad: {v:.1f}%",
        "TASA_MAX_ENT": lambda v: f"Su tasa más alta con la entidad: {v:.1f}%",
        "TASA_MAXIMA_ACTUAL_ENT": lambda v: f"Paga hoy una tasa de {v:.1f}%",
        "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL": lambda v: f"Ticket promedio de S/ {v:,.0f}",
        "MONTO_DESEMBOLSADO_ENT": lambda v: f"Le han desembolsado S/ {v:,.0f} en total",
        "PLAZO_PROM_MESES_ENT": lambda v: f"Suele tomar créditos a {v:.0f} meses",
        "INGRESO": lambda v: f"Ingreso estimado S/ {v:,.0f}",
        "PROM_INC_RCC_ULT60M": lambda v: f"Cuando se endeuda, sube en promedio S/ {v:,.0f}",
    }.get(col)
    if f is None:
        return "Movimiento de saldo reciente" if col.startswith("SALDO_") else col.replace("_", " ").capitalize()
    try:
        return f(float(v))
    except Exception:
        return None

def preparar(df, cats):
    X = df.drop(columns=[c for c in ["ID_REGISTRO", "FECHA", "TARGET"] if c in df.columns]).copy()
    for c in cats:
        X[c] = pd.Categorical(X[c].astype(object).where(X[c].notna(), None), categories=sorted(cats[c]))
    return X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenamiento", default="entrenamiento.csv")
    ap.add_argument("--prueba", default="prueba.csv")
    ap.add_argument("--envio", default="envio_B_historial_leve.csv", help="CSV ID_REGISTRO,PROBABILIDAD del modelo final")
    ap.add_argument("--salida", default="datos")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    tr = pd.read_csv(a.entrenamiento); te = pd.read_csv(a.prueba)
    cats = {c: set(tr[c].dropna().astype(str)) | set(te[c].dropna().astype(str))
            for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c]) and c not in ("ID_REGISTRO", "FECHA")}
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=42)

    # 1) Validación limpia: entrenar may-jun, evaluar agosto (clientes distintos, sin fuga)
    m_tr = tr.FECHA.isin(["2025-05-31", "2025-06-30"]); m_va = tr.FECHA.eq("2025-08-31")
    mod = lgb.LGBMClassifier(**params).fit(preparar(tr[m_tr], cats), tr.loc[m_tr, "TARGET"])
    p_va = mod.predict_proba(preparar(tr[m_va], cats))[:, 1]
    print(f"AUC validación agosto (may-jun -> ago): {roc_auc_score(tr.loc[m_va,'TARGET'], p_va):.4f}")
    val = tr.loc[m_va, ["NROENT_DIR_CONSUMO_RCC_3M", "TARGET"]].copy()
    val["PROB_MODELO"] = p_va
    val.to_csv(f"{a.salida}/validacion_agosto.csv", index=False)

    # 2) Modelo explicativo con todos los meses -> motivos (contribuciones SHAP de LightGBM) para la prueba
    mod_all = lgb.LGBMClassifier(**params).fit(preparar(tr, cats), tr["TARGET"])
    Xte = preparar(te, cats)
    contrib = mod_all.predict(Xte, pred_contrib=True)[:, :-1]
    cols = np.array(Xte.columns)
    contrib[:, [i for i, c in enumerate(cols) if c in NO_MOTIVO]] = -np.inf
    top = np.argsort(-contrib, axis=1)[:, :3]
    motivos = [[texto_motivo(cols[j], te.iloc[i][cols[j]]) if contrib[i, j] > 0 else None for j in top[i]]
               for i in range(len(te))]

    env = pd.read_csv(a.envio)
    out = te[["ID_REGISTRO"]].merge(env, on="ID_REGISTRO", how="left")
    if out.PROBABILIDAD.isna().any():
        raise SystemExit("El envío no cubre todos los ID_REGISTRO de la prueba")
    out[["MOTIVO_1", "MOTIVO_2", "MOTIVO_3"]] = pd.DataFrame(motivos, index=out.index)
    keep = ["NROENT_TOT_RCC", "NROENT_DIR_CONSUMO_RCC_3M", "SOW_ENT", "AVANCE_CUO_TOT", "MESES_PENDIENTES_MAX",
            "ANTIGUEDAD_PRIMER_DESEM_ENT", "PEOR_CALIFICACION_RCC_ULT12M", "PEOR_ATRASO_RCC", "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL",
            "GENERO", "EDAD"]
    out = pd.concat([out, te[keep].reset_index(drop=True)], axis=1)
    out.sort_values("PROBABILIDAD", ascending=False).to_csv(f"{a.salida}/cartera_puntuada.csv", index=False)
    print(f"Listo: {len(out):,} clientes puntuados en {a.salida}/")

if __name__ == "__main__":
    main()
