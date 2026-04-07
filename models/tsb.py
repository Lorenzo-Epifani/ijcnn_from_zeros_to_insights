import pandas as pd

def tsb_multiseries(
    dataframe: pd.DataFrame,
    train_len: int,
    test_len: int,
    alpha: float = 0.3,
    beta: float = 0.3,
    value_cols: list | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Per ogni colonna (serie) numerica:
      - per i = 0 .. i_max (dove i_max = n - (train_len + test_len))
        * fitta TSB sulle prime (train_len + i) righe
        * produce un forecast di lunghezza test_len (costante per TSB: p*z)
        * confronta con i valori reali corrispondenti e salva:
            sample_id, y_test, out_reg, out_cls_prob
    Ritorna un dizionario {nome_colonna: DataFrame}
    """
    df = dataframe.copy()
    n = len(df)
    if n == 0:
        raise ValueError("DataFrame vuoto.")
    if train_len <= 0 or train_len > n:
        raise ValueError(f"train_len deve stare in (0, {n}].")
    if test_len < 1:
        raise ValueError("test_len deve essere >= 1.")

    # Colonne da processare: numeriche, escludendo TIMESTAMP (se presente) salvo esplicita lista
    if value_cols is None:
        value_cols = [c for c in df.select_dtypes(include="number").columns if c != "TIMESTAMP"]
    else:
        # filtra a numeriche e rimuovi TIMESTAMP se presente
        value_cols = [c for c in value_cols if c in df.columns and c != "TIMESTAMP" and pd.api.types.is_numeric_dtype(df[c])]

    if not value_cols:
        raise ValueError("Nessuna colonna numerica valida trovata.")

    # indice massimo di sample_id tale che (i + train_len + test_len) <= n
    i_max = n - (train_len + test_len)
    if i_max < 0:
        raise ValueError("train_len + test_len eccede la lunghezza del DataFrame.")

    out_dict: dict[str, pd.DataFrame] = {}

    for col in value_cols:
        y = df[col].fillna(0).astype(float).values
        records = []

        for sample_id in range(i_max + 1):
            train_end = train_len + sample_id  # esclusivo
            # --- Fit TSB su [0 .. train_end-1] ---
            p = 0.0
            z = 0.0
            # (regola TSB “standard”: aggiorna p sempre, z solo se y>0)
            for t in range(train_end):
                yt = y[t]
                It = 1.0 if yt > 0.0 else 0.0
                p = p + alpha * (It - p)
                if It == 1.0:
                    z = z + beta * (yt - z)

            # Forecast multi-step (orizzonte test_len): per TSB è costante = p*z
            f = p * z
            p_const = p

            test_start = train_end
            test_end = train_end + test_len  # esclusivo
            y_test_seg = y[test_start:test_end]

            # Salva righe
            for yt in y_test_seg:
                records.append({
                    "sample_id": sample_id,
                    "y_test": float(yt),
                    "out_reg": float(f),
                    "out_cls_prob": float(p_const),
                })

        out_dict[col] = pd.DataFrame.from_records(
            records, columns=["sample_id", "y_test", "out_reg", "out_cls_prob"]
        )

    return out_dict
