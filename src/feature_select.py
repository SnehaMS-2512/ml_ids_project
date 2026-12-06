import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif


def select_features(X, y, k=20, var_threshold=0.01):
    # Step 1: Remove near-constant features
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_var = var_selector.fit_transform(X)
    kept_cols_var = X.columns[var_selector.get_support()]
    X_var_df = pd.DataFrame(X_var, columns=kept_cols_var)

    # Step 2: Rank and select top-k features using Mutual Information
    k = min(k, X_var_df.shape[1])
    mi_selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_selected = mi_selector.fit_transform(X_var_df, y)
    selected_features = list(X_var_df.columns[mi_selector.get_support()])

    selector_bundle = {
        "var_selector": var_selector,
        "mi_selector": mi_selector,
        "selected_features": selected_features,
    }
    return pd.DataFrame(X_selected, columns=selected_features), selector_bundle


def transform_features(X, selector_bundle):
    X_var = selector_bundle["var_selector"].transform(X)
    X_sel = selector_bundle["mi_selector"].transform(X_var)
    return pd.DataFrame(X_sel, columns=selector_bundle["selected_features"])