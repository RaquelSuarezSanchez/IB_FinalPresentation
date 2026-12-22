# IB_FinalPresentation

Clasificación binaria de tumores de mama (**Benigno vs. Maligno**) con Machine Learning clásico sobre el dataset **Wisconsin Diagnostic Breast Cancer (WDBC)** (`data.csv`).

## Resumen del flujo (`main.ipynb`)

1. **Limpieza y exploración:** 569 muestras × 30 variables numéricas tras eliminar `Unnamed: 32` (569 nulos) e `id`. Distribución de clases: `357` benignos (`62.74%`) y `212` malignos (`37.26%`).
2. **Colinealidad:** 21 pares de variables con `|r| > 0.90`.
3. **Validación sin *data leakage*:** partición estratificada 80/20 (`455` train / `114` test) y validación cruzada estratificada de 5 folds solo sobre `X_train`, encapsulando `StandardScaler` y `SelectKBest(f_classif)` dentro de `Pipeline`.
4. **Modelos comparados:** `Logistic Regression`, `SVM (RBF)` y `Random Forest`.
5. **Selección de variables:** evaluación de `k ∈ {10, 15, 20, 25}` frente a las 30 variables originales.
6. **Interpretabilidad:** coeficientes estandarizados y *permutation importance* (F1 en test).

## Resultados finales en Test (`Logistic Regression`, `k = 20`, `n = 114`)

| Métrica | Valor |
|---|---:|
| Accuracy | 0.9825 |
| Precision | 1.0000 |
| Recall | 0.9524 |
| F1-score | 0.9756 |
| ROC-AUC | 0.9964 |

Matriz de confusión: `TN = 72`, `FP = 0`, `FN = 2`, `TP = 40`.

## Uso

```bash
pip install -r requirements.txt
```

Abrir y ejecutar `main.ipynb`.
