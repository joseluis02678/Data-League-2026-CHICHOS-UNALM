# A Tiempo — CHICHOS UNALM 
## Data League 2026 
### Reto 1

Le decimos al asesor **a quién llamar este mes**, antes que la competencia.

## Problema
Predecir la probabilidad de que cada cliente tome un **crédito de consumo el próximo mes**, usando su información en el sistema financiero (deudas, tarjetas, número de entidades, vencimientos, clasificación) y datos demográficos.

## Métrica (envío elegido en Kaggle: `envio_B_historial_leve`)
| Métrica | Valor |
|---|---|
| ROC-AUC público (Kaggle) | **0.723665** |
| ROC-AUC privado (Kaggle) | **0.729591** (puesto 10) |
| ROC-AUC validación sin fuga (may–jun → ago) | ~0.72 |

El notebook `notebooks/pipeline_B_colab.ipynb` genera el archivo de envío que obtiene esta métrica.

## Estructura del repositorio
```
data/            Vacía. Aquí se colocan los archivos de train y test (no se publican por las bases).
notebooks/       pipeline_B_colab.ipynb: preparación, modelo y predicción (reproduce el envío).
app/             MVP "A Tiempo" en Streamlit (lista de llamadas para el asesor).
requirements.txt Librerías y versiones.
README.md        Este archivo.
```

## Cómo reproducir el envío (paso a paso)
1. Abrir `notebooks/pipeline_B_colab.ipynb` en Google Colab.
2. Subir a `/content/` los archivos de entrenamiento y prueba de la competencia (o un zip con ellos).
3. Ejecutar todas las celdas en orden (*Entorno de ejecución → Ejecutar todas*). La primera celda instala `catboost`.
4. Se genera el CSV de envío (`ID`, probabilidad), listo para subir a Kaggle.

Semillas fijas en el notebook para reproducibilidad.

## Modelo
- Ensamble por promedio de rangos de **LightGBM + XGBoost + CatBoost**, regularizados y con pocos árboles.
- Variables de deuda, uso de tarjeta, número de entidades y vencimientos, más variables de tiempo.
- Ajuste leve por historial del cliente (variante B).
- **Validación sin fuga:** los mismos clientes se repiten entre meses; validar con meses vecinos infla el AUC (~0.80). Entrenamos con may–jun y validamos en meses posteriores (~0.72), coherente con Kaggle.

## MVP: app A Tiempo (Streamlit)
```bash
cd app
pip install -r requirements.txt
python preparar_datos.py     # genera los datos de la app a partir de train y test en data/
python -m streamlit run app.py
```
La app muestra al asesor la lista de clientes ordenada por probabilidad, el motivo de cada uno, un mensaje sugerido y los desembolsos esperados.

**Resultados en validación:** llamando al 20% de clientes se capta el 41% de los créditos (azar: 20%); 2.5 llamadas por desembolso (azar: 5.2); desembolsos estimados 12,593 vs 13,267 reales (5% de error).

## Uso responsable
- AUC similar por género (F 0.751 / M 0.739) y por grupos de edad (0.71–0.76).
- El modelo prioriza; el asesor decide y la aprobación del crédito sigue la evaluación de riesgo del banco.
- Se usó IA como apoyo en el código.

## Equipo
CHICHOS UNALM — Universidad Nacional Agraria La Molina.
