# Scoring-crediticio-Logit-
Proyecto con base en el modulo 11 de Bases de la Inversion y Financiacion sobre scores y probabilidad de default
# Scoring crediticio con regresión logística

Modelo de probabilidad de default (PD) para crédito de consumo, con pipeline completo: limpieza en SQL, análisis exploratorio, Weight of Evidence / Information Value, modelo logístico (GLM Binomial), validación out-of-sample, umbral de aprobación por análisis de costos y scorecard en escala de puntos.

**Herramientas:** Python (pandas, statsmodels, scikit-learn, matplotlib) · SQL (SQLite)
**Datos:** [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle), `cs-training.csv`

---

## Resultados principales

| Métrica (conjunto de test, 30%) | Valor |
|---|---|
| AUC | 0,849 |
| Gini | 0,698 |
| KS | 0,535 |
| AUC / KS en train | 0,847 / 0,536 (sin señales de sobreajuste) |

Con una política de aprobación de **PD < 8%**:

| Indicador | Valor |
|---|---|
| Tasa de rechazo | 20,4% |
| Recall (defaulters detectados) | 69,2% |
| Tasa de default en la cartera aprobada | 2,6% (vs. 6,7% de la base sin modelo) |
| Precisión (rechazados que hubieran caído en default) | 22,7% |

---

## Datos

- 150.000 observaciones, 10 variables explicativas y una variable objetivo binaria: `SeriousDlqin2yrs` (mora de 90 días o más en los siguientes 2 años). Tasa de default: **6,7%** (base desbalanceada).
- Tras la limpieza quedan 149.999 filas.

### Tratamiento de datos (SQL)

| Problema | Tratamiento |
|---|---|
| `MonthlyIncome` con nulos (~20%) | Imputación con la mediana (5.400) y flag `flag_ingreso_nulo` |
| `RevolvingUtilizationOfUnsecuredLines` > 1 | Tope en 1 y flag `flag_sobre_limite` |
| Códigos centinela 96 y 98 en las variables de atraso (269 filas) | Convertidos a nulo, luego imputados con 0 y marcados con `flag_atraso_sentinela` |
| `age = 0` (error de carga) | Filas excluidas (`age >= 18`) |
| `NumberOfDependents` con nulos | Imputación |

Los nulos de ingreso coinciden con valores extremos de `DebtRatio`, porque el ratio se calcula sobre un ingreso no informado.

---

## Metodología

1. **Limpieza y feature engineering en SQL** (SQLite) y lectura en Python con `pd.read_sql`.
2. **EDA:** distribuciones por clase (default vs. no default) y matriz de correlaciones.
3. **Split estratificado 70/30** (`random_state=42`). WoE, IV y correlaciones se calculan solo sobre `train`.
4. **WoE e IV** por variable (deciles para variables continuas; valores directos, con tope en 5, para conteos de atrasos).
5. **Modelo:** GLM Binomial (link logit) con `statsmodels`.
6. **Validación:** AUC, Gini y KS en train y test; matriz de confusión con umbral de 8%.
7. **Umbral óptimo por costos:** barrido de umbrales sobre `train` para distintos ratios de costo FN:FP.
8. **Scorecard:** conversión del score logit a puntos (base 600, odds 50:1, PDO 20).
9. **Calibración** por tramos de puntaje con intervalos de confianza.

### Information Value (train)

| Variable | IV |
|---|---|
| `revol_util` | 1,110 |
| `atraso_90` | 0,846 |
| `atraso_30_59` | 0,688 |
| `atraso_60_89` | 0,556 |
| `age` | 0,242 |
| `flag_sobre_limite` | 0,239 |
| `DebtRatio` | 0,076 |
| `ingreso_imp` | 0,068 |
| `NumberOfOpenCreditLinesAndLoans` | 0,067 |
| `NumberRealEstateLoansOrLines` | 0,064 |
| `flag_atraso_sentinela` | 0,037 |
| `dependientes_imp` | 0,033 |
| `flag_ingreso_nulo` | 0,010 |

La utilización de crédito rotativo y los atrasos dominan el poder predictivo. La relación de `revol_util` con el default **no es monótona**: los clientes con utilización cercana a cero tienen más default (2,5%) que los de utilización baja (1,4%).

---

## Modelo final

Variables: `revol_util`, `atraso_30_59`, `atraso_60_89`, `atraso_90`, `age`, `flag_sobre_limite`, `flag_atraso_sentinela`. Todos los coeficientes son significativos (p < 0,001) y con el signo esperado.

| Variable | Coeficiente | Odds ratio | IC 95% del OR |
|---|---|---|---|
| Intercepto | -3,256 | 0,039 | 0,034 – 0,044 |
| `revol_util` | 1,876 | 6,53 | 6,02 – 7,07 |
| `atraso_30_59` | 0,446 | 1,56 | 1,52 – 1,60 |
| `atraso_60_89` | 0,621 | 1,86 | 1,77 – 1,96 |
| `atraso_90` | 0,632 | 1,88 | 1,81 – 1,95 |
| `age` | -0,015 | 0,985 | 0,983 – 0,987 |
| `flag_sobre_limite` | 0,353 | 1,42 | 1,28 – 1,58 |
| `flag_atraso_sentinela` | 2,050 | 7,76 | 5,78 – 10,44 |

**Lectura:**

- Pasar de utilización 0 a 1 multiplica los odds de default por ~6,5.
- Cada atraso adicional (30-59, 60-89 o 90+ días) aumenta los odds entre 56% y 88%.
- Cada año de edad reduce los odds un 1,5% (~14% por cada 10 años).
- El efecto de las variables sobre la **probabilidad** no es lineal: un mismo coeficiente se traduce en un cambio de PD distinto según el nivel de partida (la función logística es una S).
- `flag_atraso_sentinela` tiene un OR muy alto pero se apoya en pocas observaciones (269 filas), de ahí su intervalo amplio.

El score del modelo es el logit de la PD: `score = ln(PD / (1 − PD))`. Para un umbral de PD del 8%, el score mínimo es **−2,442**.

---

## Umbral de aprobación por costos

Un umbral fijo es una política, no un óptimo. Se barrieron umbrales sobre `train` asumiendo que aprobar un cliente que cae en default (FN) cuesta entre 3 y 15 veces lo que cuesta rechazar uno bueno (FP):

| Costo FN : FP | Umbral óptimo (empírico) | Umbral teórico `1/(1+ratio)` |
|---|---|---|
| 3 : 1 | 19% | 25% |
| 5 : 1 | 16% | 17% |
| 8 : 1 | 10% | 11% |
| 15 : 1 | 5% | 6% |

La cercanía entre el óptimo empírico y el teórico es un chequeo indirecto de calibración. El ratio de costos es un **supuesto**: en una entidad real se estima con LGD, margen de intereses y costo de fondeo.

---

## Scorecard

Parámetros de diseño: **base 600 puntos, odds 50:1, PDO 20** (factor 28,85; offset 487,12). A más puntos, menos riesgo.

- Un umbral de PD del 8% equivale a **557,6 puntos**.
- En test, los puntos tienen media 580, mediana 591 y rango 212 – 626.
- La transformación es monótona, por lo que AUC, Gini y KS no cambian.

### Calibración por tramo de puntaje (test)

| Tramo | Clientes | PD media | Default observado | IC 95% |
|---|---|---|---|---|
| < 480 | 697 | 74,5% | 59,7% | 56,0% – 63,3% |
| 480 – 520 | 1.518 | 36,5% | 43,0% | 40,5% – 45,4% |
| 520 – 560 | 7.631 | 12,5% | 14,0% | 13,2% – 14,8% |
| 560 – 600 | 21.376 | 3,5% | 3,6% | 3,3% – 3,8% |
| ≥ 600 | 13.778 | 1,6% | 0,8% | 0,6% – 0,9% |

- **Discriminación:** la tasa de default observada baja de forma monótona al subir el puntaje. Los tramos bajo 520 puntos son el 4,9% de los clientes y concentran el 35,5% de los defaults.
- **Calibración:** buena en el tramo central (560-600, 47,5% de la cartera). El modelo **sobreestima** la PD en los dos extremos (< 480 y ≥ 600) y la **subestima** en los tramos intermedios de riesgo (480-560).

---

## Limitaciones

**Datos y diseño**
- Base de crédito de consumo de EE.UU.; no representa el mercado argentino ni otro contexto regulatorio.
- Solo incluye clientes que recibieron crédito (sesgo de selección: sin información de los rechazados).
- Un único split aleatorio. La base no tiene fechas, por lo que no hay validación out-of-time ni medida de estabilidad.
- La mediana de ingresos se calculó antes del split (fuga menor).
- La documentación pública de la base no precisa la alineación temporal entre las variables de atraso y el target; si se solaparan, el poder predictivo de los atrasos estaría sobrestimado.
- Default definido como mora de 90+ días en 2 años; no coincide con una PD a 12 meses (IFRS 9 / Basilea). No se modelan LGD ni EAD.

**Modelo**
- **Linealidad en el logit:** `revol_util` y otras variables entran de forma lineal, y la tabla de calibración refleja las consecuencias (sobreestimación en extremos, subestimación en tramos intermedios).
- **Selección de variables manual** (significancia, IV y correlaciones). Las variables excluidas (`DebtRatio`, `ingreso_imp`, `credit lines`, `real estate`, `dependientes`) eran estadísticamente significativas en el modelo completo (log-verosimilitud −19.575 vs. −19.699 del reducido); se excluyeron por parsimonia y no se comparó el AUC del modelo completo.
- Multicolinealidad entre las variables de atraso no evaluada con VIF.
- El ratio de costos del umbral óptimo es un supuesto, y el umbral óptimo no se reporta en test.
- La escala de puntos usa un odds base de 50:1 por convención, con odds de cartera de ~14:1, lo que comprime los puntajes en la parte alta.
- El uso de `age` como variable puede tener restricciones regulatorias o de equidad según la jurisdicción.

---

## Mejoras propuestas

| Limitación | Mejora |
|---|---|
| Calibración en extremos y tramos intermedios | Bins o WoE para `revol_util`, splines, flag `revol_util == 0`, calibración isotónica o de Platt |
| Selección manual de variables | Comparar modelos por AIC/BIC, deviance, test de razón de verosimilitud y AUC en validación cruzada; regularización L1 |
| Un único split | Validación cruzada estratificada, IC del AUC por bootstrap, PSI entre train y test |
| Sin benchmark no lineal | Comparar contra gradient boosting para medir el costo de la interpretabilidad |
| Sin pérdida esperada | Agregar LGD y EAD (supuestos) para calcular la pérdida esperada de la cartera |
| Ratio de costos supuesto | Estimarlo con margen, LGD y costo de fondeo; fijar el umbral por rentabilidad |
| Scorecard simple | Tabla de puntos por característica (scorecard clásica con WoE) |
| Multicolinealidad | VIF y comparación con una variable agregada de atrasos |
| Equidad | Análisis del desempeño por grupos de edad |

---

## Estructura del repositorio

```
.
├── Scoring_crediticio_Logit.ipynb   # análisis completo
├── cs-training.csv                  # datos originales (Kaggle)
├── DatabaseSQL_Scoring.db           # base SQLite con la tabla clientes_limpio
├── clientes_limpio.sql              # dump SQL de la tabla limpia
└── README.md
```

## Cómo reproducirlo

1. Descargar `cs-training.csv` desde Kaggle (Give Me Some Credit).
2. Cargar el CSV en SQLite, aplicar la limpieza y guardar la tabla `clientes_limpio`, o usar `DatabaseSQL_Scoring.db` / `clientes_limpio.sql`.
3. Ajustar las rutas de los archivos en el notebook (celdas de lectura de datos).
4. Instalar dependencias: `pip install numpy pandas matplotlib statsmodels scikit-learn scipy`.
5. Ejecutar el notebook de principio a fin.

La partición train/test usa `random_state=42`, por lo que los resultados son reproducibles.
