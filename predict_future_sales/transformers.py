"""Transformadores propios del pipeline de ingeniería de características (Proyecto 2).

Todos reciben y devuelven DataFrames de pandas y aprenden sus parámetros solo en `fit`,
para que el pipeline no tenga fuga de información.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Imputación
# ---------------------------------------------------------------------------
class ArbitraryImputer(BaseEstimator, TransformerMixin):
    """Rellena los faltantes de `variables` con un valor fijo."""

    def __init__(self, variables, value=0):
        self.variables = variables
        self.value = value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variables] = X[self.variables].fillna(self.value)
        return X


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Rellena `variable` con la mediana de su grupo; si el grupo no tiene mediana, usa la global."""

    def __init__(self, variable, group):
        self.variable = variable
        self.group = group

    def fit(self, X, y=None):
        self.medians_ = X.groupby(self.group)[self.variable].median().dropna().to_dict()
        self.global_median_ = float(X[self.variable].median())
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variable] = (
            X[self.variable]
            .fillna(X[self.group].map(self.medians_))
            .fillna(self.global_median_)
            .astype("float32")
        )
        return X


class CategoricalImputer(BaseEstimator, TransformerMixin):
    """Rellena los faltantes categóricos con una etiqueta (por defecto, "Desconocido")."""

    def __init__(self, variables, fill_value="Desconocido"):
        self.variables = variables
        self.fill_value = fill_value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for var in self.variables:
            if isinstance(X[var].dtype, pd.CategoricalDtype) and self.fill_value not in X[var].cat.categories:
                X[var] = X[var].cat.add_categories(self.fill_value)
            X[var] = X[var].fillna(self.fill_value)
        return X


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------
class Capper(BaseEstimator, TransformerMixin):
    """Recorta `variables` a límites fijos [lower, upper]."""

    def __init__(self, variables, lower=None, upper=None):
        self.variables = variables
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variables] = X[self.variables].clip(lower=self.lower, upper=self.upper)
        return X


class QuantileCapper(BaseEstimator, TransformerMixin):
    """Recorta `variables` en el percentil `q` aprendido en fit (límite superior)."""

    def __init__(self, variables, q=0.99):
        self.variables = variables
        self.q = q

    def fit(self, X, y=None):
        self.upper_ = {var: float(X[var].quantile(self.q)) for var in self.variables}
        return self

    def transform(self, X):
        X = X.copy()
        for var in self.variables:
            X[var] = X[var].clip(upper=self.upper_[var])
        return X


# ---------------------------------------------------------------------------
# Codificación
# ---------------------------------------------------------------------------
class Mapper(BaseEstimator, TransformerMixin):
    """Reemplaza los valores de `variables` según el diccionario `mappings`.

    Los valores que no están en el diccionario reciben `unknown_value`.
    """

    def __init__(self, variables, mappings, unknown_value=-1):
        self.variables = variables
        self.mappings = mappings
        self.unknown_value = unknown_value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for var in self.variables:
            X[var] = (
                X[var].astype(object).map(self.mappings)
                .fillna(self.unknown_value).astype("float32")
            )
        return X


class OrderedOrdinalMapper(BaseEstimator, TransformerMixin):
    """Codificación ordinal ordenada por la media del objetivo.

    En fit construye, para cada variable, el diccionario {categoría: posición}
    (de menor a mayor venta promedio) y en transform lo aplica con `Mapper`.
    """

    def __init__(self, variables, target_clip=(0, 20), unknown_value=-1):
        self.variables = variables
        self.target_clip = target_clip
        self.unknown_value = unknown_value

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index).clip(*self.target_clip)
        self.mappings_ = {}
        for var in self.variables:
            medias = y.groupby(X[var].astype(object)).mean().sort_values()
            self.mappings_[var] = {cat: i for i, cat in enumerate(medias.index)}
        return self

    def transform(self, X):
        for var in self.variables:
            X = Mapper([var], self.mappings_[var], self.unknown_value).transform(X)
        return X


class OneHotEncoderDF(BaseEstimator, TransformerMixin):
    """One-hot de `variables` con las categorías vistas en fit (las no vistas quedan en 0).

    Las columnas se nombran `var_00`, `var_01`, ... para que sean compatibles con
    LightGBM y XGBoost (no aceptan comas ni otros caracteres especiales en los nombres).
    La correspondencia número -> categoría queda en `self.categories_[var]`.
    """

    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.categories_ = {
            var: sorted(X[var].dropna().astype(str).unique()) for var in self.variables
        }
        return self

    def transform(self, X):
        X = X.copy()
        for var in self.variables:
            valores = X[var].astype(str)
            for i, cat in enumerate(self.categories_[var]):
                X[f"{var}_{i:02d}"] = (valores == cat).astype("int8")
            X = X.drop(columns=var)
        return X


# ---------------------------------------------------------------------------
# Transformación y escalado
# ---------------------------------------------------------------------------
class Log1pTransformer(BaseEstimator, TransformerMixin):
    """Aplica log(1 + x) a `variables` (requiere valores >= 0, garantizado por el capping)."""

    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variables] = np.log1p(X[self.variables].astype("float32"))
        return X


class StandardScalerDF(BaseEstimator, TransformerMixin):
    """StandardScaler sobre `variables`, conservando el DataFrame."""

    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X[self.variables].astype("float32"))
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variables] = self.scaler_.transform(X[self.variables].astype("float32")).astype("float32")
        return X


class DropFeatures(BaseEstimator, TransformerMixin):
    """Elimina columnas que no deben entrar al modelo (si existen)."""

    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[v for v in self.variables if v in X.columns])