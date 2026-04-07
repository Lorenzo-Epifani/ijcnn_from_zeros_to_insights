import numpy as np
from numpy import array as npar
import pandas as pd

def rmsse_multi(train_data: pd.DataFrame, results: dict[str, pd.DataFrame], mode="mask") -> dict[float, float,]:
    """
    Calcola l'RMSSE complessivo per soglie da 0.10 a 0.90 (passo 0.10).
    'results' è un dizionario {nome_serie: DataFrame(sample_id, y_test, out_reg, out_cls_prob)}.
    Il valore complessivo è la media delle RMSSE per-serie (ignorando inf/NaN).
    """
    articles = set(results["article"].tolist())

    train_num = train_data.select_dtypes(include=['number'])
    train_num=train_num.copy()
    for c in train_num.columns:
        train_num[c] = pd.to_numeric(train_num[c], errors="coerce").fillna(3e-8)
    cols_str = {c for c in train_num.columns if isinstance(c, str)}

    # Intersezione: tieni in articles solo le voci che sono colonne del df
    articles = [a for a in articles if a in cols_str]

    # Riduci train_num alle sole colonne presenti in articles
    train_num = train_num.loc[:, [c for c in train_num.columns if c in set(articles)]]
    if "out_cls_prob" in results.columns:
        out: dict[float, float] = {}
        thresholds = [round(t, 2) for t in np.arange(0.0, 1.1, 0.1)]
        for thr in thresholds:
            articles_rmsses = []
            for article in articles:
                # serve la colonna di train corrispondente
                artdf=results[results["article"] == article]

                y_train = train_num[article].to_numpy(dtype=float)

                # estrai segmenti test/pred per la serie, coerenti con il tuo formato
                y_true = pd.to_numeric(artdf["y_test"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

                out_reg = pd.to_numeric(artdf["out_reg"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                prob = pd.to_numeric(artdf["out_cls_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                match mode:
                    case "mask":
                        y_pred = np.where(prob > thr, out_reg, 0.0)
                    case "prod":
                        y_pred = out_reg * prob


                val = rmsse(y_train=y_train, y_true=y_true, y_pred=y_pred)
                if np.isfinite(val):
                    articles_rmsses.append(val)

            out[thr] = float(np.mean(articles_rmsses)) if len(articles_rmsses) > 0 else np.nan
    else:
        articles_rmsses = []
        
        for article in articles:
            artdf=results[results["article"] == article]
            y_train = train_num[article].to_numpy(dtype=float)
            y_true = pd.to_numeric(artdf["y_test"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            
            y_pred = pd.to_numeric(artdf["out_reg"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            val = rmsse(y_train=y_train, y_true=y_true, y_pred=y_pred)
            if np.isfinite(val):
                articles_rmsses.append(val)
        out = float(np.mean(articles_rmsses)) if len(articles_rmsses) > 0 else np.nan
    return out

def rmsse(y_train, y_true, y_pred):
    """
    Calcola la Root Mean Squared Scaled Error (RMSSE)

    Parameters:
        y_train (array-like): Serie storica (dati di addestramento)
        y_true (array-like): Valori reali (dati di test)
        y_pred (array-like): Valori previsti

    Returns:
        float: RMSSE
    """
    y_train = np.array(y_train)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    h = len(y_true)
    
    # Numeratore: RMSE tra y_true e y_pred
    numerator = np.mean((y_true - y_pred) ** 2)

    # Denominatore: media dei quadrati dei differenziali della serie storica
    denominator = np.mean(np.diff(y_train) ** 2)
    
    if denominator == 0:
        return np.inf  # per evitare divisione per zero

    return np.sqrt(numerator / denominator)

def bitmask(arr):
    return (npar(arr) > 0).astype(int)

def pad_tail(arr,am):
    padded = np.pad(arr, (0, am), constant_values=0)
    return padded
def pad_head(arr,am):
    padded = np.pad(arr, (am, 0), constant_values=0)  # (pad_left, pad_right)
    return padded



def zr_error(real, forecast):
    assert len(real) == len(forecast), "Le serie devono avere la stessa lunghezza"

    n = len(real)
    
    

