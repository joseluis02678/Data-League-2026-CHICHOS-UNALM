# A Tiempo — Copiloto Comercial Predictivo
**Data League 2026 · Reto 1** | **Equipo:** CHICHOS UNALM

> Priorizamos **a quién llamar este mes** antes que la competencia, combinando probabilidad de colocación de crédito de consumo con explicabilidad comercial.

---

## 1. Problema de negocio
Predecir la probabilidad de que cada cliente tome un **crédito de consumo el próximo mes** a partir de su comportamiento en el sistema financiero (endeudamiento, uso de tarjetas, número de entidades, vencimientos y calificación SBS) y variables sociodemográficas, optimizando la gestión de los asesores comerciales.

---

## 2. Métricas y reproducibilidad (`envio_B_historial_leve.csv`)
El archivo oficial de envío se genera ejecutando `notebooks/pipeline_B_colab.ipynb` con semillas fijas:

| Métrica | Valor | Observación |
|---|---|---|
| **ROC-AUC Público (Kaggle)** | **0.723665** | Envío oficial elegido |
| **ROC-AUC Privado (Kaggle)** | **0.729591** | **Top 10** en Leaderboard |
| **ROC-AUC Validación sin fuga** | **~0.7215** | Entrenamiento may–jun → evaluación agosto |

### Posición oficial en el Leaderboard Privado (Top 10)
![Leaderboard Privado Kaggle - Top 10 CHICHOS UNALM](assets/Semifinales-Kaggle-2.png)

---

## 3. MVP: Copiloto Comercial en Streamlit (`src/app.py`)
El aplicativo traduce las probabilidades en acción comercial: muestra al asesor la cartera ordenada por propensión, los factores explicativos de cada cliente, un guion sugerido de contacto y la proyección de desembolsos esperados.

### Vista principal: Lista priorizada de llamadas y explicabilidad por cliente
![Vista principal del MVP A Tiempo en Streamlit](assets/Aplicacion-Streamlit-v2.png)

### Simulación de campaña y gestión comercial
![Módulo de planificación y gestión comercial en Streamlit](assets/Aplicacion-Streamlit-2-v2.png)

**Impacto comercial en validación:**
- Llamando solo al **20 %** superior de la cartera se capta el **41 %** de los desembolsos (vs. 20 % al azar).
- Eficiencia de **2.5 llamadas por desembolso** (vs. 5.2 sin modelo).
- Calibración de volumen: **12,593** desembolsos estimados vs. **13,267** reales (~5 % de error).

Para ejecutarlo localmente desde la raíz del proyecto:
```bash
pip install -r requirements.txt
# Opcional: regenerar datos del MVP si colocaste train/test en data/
# python src/preparar_datos.py
streamlit run src/app.py
```

---

## 4. Metodología y enfoque técnico
- **Vinculación de clientes y validación sin fuga (*Leak-Free*):** Los mismos clientes reaparecen entre meses consecutivos; validar con meses adyacentes infla artificialmente el AUC (~0.80) por memorización. Entrenamos en **mayo–junio** y validamos en **agosto** (~0.72), logrando coherencia directa con el puntaje real de Kaggle.
- **Ingeniería de variables:** Ratios de carga financiera sobre ingreso, concentración de deuda en la entidad (*Share of Wallet*), dinámica mes a mes (`D_*`) y ajuste calibrado por historial reciente (variante B).
- **Ensamble:** Promedio por rangos (*Rank Averaging*) de **LightGBM** (optimizado con Optuna) + **XGBoost** + **CatBoost** con múltiples semillas.

---

## 5. Estructura del repositorio
```text
├── assets/                      # Capturas del MVP en Streamlit y resultados en Kaggle
├── data/                        # Carpeta vacía: colocar aquí entrenamiento.csv, prueba.csv y plantilla_envio.csv
├── datos/                       # Datos ligeros preprocesados para ejecutar el MVP directamente
├── notebooks/
│   └── pipeline_B_colab.ipynb   # Limpieza, ingeniería de variables, validación temporal y ensamble final
├── src/
│   ├── preparar_datos.py        # Pipeline de preparación de cartera para el aplicativo
│   └── app.py                   # MVP "A Tiempo" en Streamlit (lista priorizada de llamadas)
├── .streamlit/                  # Configuración visual del aplicativo
├── A_Tiempo_pitch_FINAL-1.pptx  # Presentación ejecutiva (Pitch de 6 minutos)
├── requirements.txt             # Librerías y versiones requeridas
└── README.md                    # Documentación general del proyecto
```

---

## 6. Cómo reproducir el envío paso a paso
1. **Colocar los datos:** Descargar los archivos de la competencia (`entrenamiento.csv`, `prueba.csv` y `plantilla_envio.csv`) y guardarlos dentro de la carpeta **`data/`**.
2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Ejecutar el notebook:** Abrir `notebooks/pipeline_B_colab.ipynb` (en Jupyter local o Google Colab) y correr todas las celdas en orden (*Run All*). El código detecta automáticamente la carpeta `data/`.
4. **Resultado:** Se generará el archivo `envios/envio_B_historial_leve.csv` con las 68,248 predicciones ordenadas según `plantilla_envio.csv`.

---

## 7. Uso responsable y ética
- **Equidad:** Desempeño consistente por género (F: `0.751` / M: `0.739`) y rangos etarios (`0.71 – 0.76`), excluyendo atributos sensibles de las explicaciones al asesor para evitar sesgos.
- **Gobernanza:** El modelo prioriza la gestión comercial; la decisión de contacto pertenece al asesor y la aprobación crediticia sigue íntegramente las políticas de riesgo del banco.

---

## Equipo — CHICHOS UNALM
Universidad Nacional Agraria La Molina (Lima, Perú)

- **José Luis Garay Ramos**
- **Paola Condor Montes**
- **Alexander Villanueva Huamani**
- **Aaron Paolo Saavedra Quispe**
