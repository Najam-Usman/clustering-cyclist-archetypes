from typing import Tuple, Optional, Dict, Union

import numpy as np
from sklearn.decomposition import PCA
import umap
from matplotlib import pyplot as plt
def scale_dataframe_standard(df):
    from sklearn.preprocessing import StandardScaler
    import pandas as pd

    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) == 0:
        raise ValueError(
            "scale_dataframe_standard found no numeric columns to scale. "
            f"Detected dtypes: {df.dtypes.unique()}"
        )

    scaler = StandardScaler()
    scaled_vals = scaler.fit_transform(df[num_cols])

    df_scaled = df.copy()
    df_scaled[num_cols] = scaled_vals

    return df_scaled, scaler


def remove_outliers_iqr(df, columns=None, factor=5):
    import pandas as pd
    df_clean = df.copy()
    
    if columns is None:
        columns = df_clean.select_dtypes(include=["float64", "int64"]).columns.tolist()
    else:
        columns = [col for col in columns if col in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[col])]
    
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR

        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    
    return df_clean

def preprocess_data(df):
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    import pandas as pd
    import random

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    df_preprocessed = preprocessor.fit_transform(df)

    all_columns = list(num_cols) + list(cat_cols)

    return pd.DataFrame(df_preprocessed, columns=all_columns, index=df.index)



def pca_umap_reduction(
    X: np.ndarray,
    *,
    pca_components: Optional[int] = None,
    pca_variance: float = 0.95,
    umap_components: int = 2,
    random_state: Union[int, None] = 42,
    umap_kwargs: Optional[Dict] = None,
    use_umap: bool = True,
    
) -> np.ndarray:
    pca = PCA(
        n_components=pca_components or pca_variance,
        svd_solver="full",
        random_state=random_state,
    ).fit(X)
    X_pca = pca.transform(X)

    from matplotlib import pyplot as plt
    import random
    if not use_umap:
        return X_pca
    
    if pca.n_components_ >= 2:
        plt.figure(figsize=(8, 6))
        plt.scatter(X_pca[:, 0], X_pca[:, 1], s=5, cmap='Spectral', alpha=0.7)
        plt.title("PCA Projection (First Two Components)")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.colorbar(label="Density")
        plt.show()

    umap_kwargs = umap_kwargs or {}
    um = umap.UMAP(
        n_components=umap_components,
        random_state=random_state,
        **umap_kwargs,
    ).fit(X_pca)
    import matplotlib.pyplot as plt

    if umap_components > 2:
        comp1, comp2 = random.sample(range(umap_components), 2)
        plt.figure(figsize=(8, 6))
        plt.scatter(um.embedding_[:, comp1], um.embedding_[:, comp2], s=5, cmap='Spectral', alpha=0.7)
        plt.title(f"UMAP Projection (Random Components {comp1 + 1} and {comp2 + 1})")
        plt.xlabel(f"Component {comp1 + 1}")
        plt.ylabel(f"Component {comp2 + 1}")
        plt.colorbar(label="Density")
        plt.show()


    return um.embedding_
