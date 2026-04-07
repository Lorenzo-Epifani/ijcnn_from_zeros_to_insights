import os
from copy import deepcopy

import pandas as pd

def get_all_files_dict(base_folder):
    result_files={}
    for root, dirs, files in os.walk(base_folder):
        for file in files:
            if not file.endswith("csv"): continue 
            path = os.path.join(root, file)
            parts = path.split("/")  # divide il percorso per cartelle
            result_files[path]={
                "model": parts[3],
                "algo": parts[4],
                "zi_rate": parts[5],
                "dataset_name": parts[6]
            }
    return result_files

def limit_columns(dataframe,limit,tsdrop=False):
    if tsdrop:  dataframe = deepcopy(dataframe.drop(columns=["ds", "TIMESTAMP"], errors="ignore"))
    cols = dataframe.columns
    n_cols = len(cols)


    step = n_cols / limit
    idxs = [int(i * step) for i in range(limit)]
    selected_cols = []
    for idx in idxs:
        j = idx
        while j < n_cols:
            col = cols[j]
            # se la colonna non ha NaN, tienila
            if not dataframe[col].isna().any():
                selected_cols.append(col)
                break
            else:
                # vai avanti alla colonna successiva
                j += 1
        # se arrivi a fine colonne e non trovi nulla → non appendere nulla
    target_data = dataframe[selected_cols]
    return target_data

def keep_num_col(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    keep only numeric columns
    """
    df_num = dataframe.apply(pd.to_numeric, errors="coerce")

    df_num = df_num.loc[:, df_num.notna().all()]

    return df_num


def dict_to_df(data: dict) -> pd.DataFrame:
    """
    data: {
      "parts_a": [ {"k1": 1, "k2": 2, "k3": 3, "k4": 4}, {"k1": ...}, ... ],
      "parts_b": [ {...}, ... ],
      ...
    }
    Ritorna un DataFrame con colonne: article, k1, k2, k3, k4
    """
    rows = []
    for article, lst in data.items():
        if not isinstance(lst, list):
            continue  # ignora valori non-lista, per sicurezza
        for d in lst:
            if isinstance(d, dict):
                rows.append({"article": article, **d})

    df = pd.DataFrame(rows)

    # Assicura che 'article' sia la prima colonna
    if not df.empty:
        other_cols = [c for c in df.columns if c != "article"]
        df = df[["article"] + other_cols]

    return df