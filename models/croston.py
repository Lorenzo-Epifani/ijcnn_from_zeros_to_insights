import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import CrostonClassic, CrostonSBA
# Assicurati che le librerie necessarie siano installate:
# pip install pandas statsforecast
def croston_sba(dataframe, exp_args):
    return croston(dataframe, exp_args, method="CrostonSBA")

def wide_to_long(df_wide, start_date="2000-01-01", freq="D"):
    n = len(df_wide)

    return (
        df_wide
        .reset_index(drop=True)
        .assign(ds=pd.date_range(start=start_date, periods=n, freq=freq))
        .melt(
            id_vars="ds",
            var_name="unique_id",
            value_name="y"
        )
    )

def croston(dataframe, exp_args, method="CrostonClassic"):
    """
    Esegue un rolling forecast utilizzando uno dei metodi Croston e raggruppa
    i risultati per serie.

    Per ogni passo di rolling (identificato da un 'sample_id'), viene generato un
    forecast di lunghezza 'forecast_horizon'. Tutti i punti di questo forecast
    condividono lo stesso 'sample_id' e lo stesso valore previsto ('out_reg').

    Args:
        dataframe (pd.DataFrame): DataFrame con colonna 'TIMESTAMP' e colonne di serie temporali.
        exp_args (dict): Dizionario di configurazione con chiavi come:
                         "train_len", "test_len", "freq", e opzionalmente "forecast_horizon".
        method (str): Metodo da utilizzare, "CrostonClassic" o "CrostonSBA".

    Returns:
        dict[str, list[dict]]: 
            Un dizionario dove ogni chiave è il nome di una serie (colonna originale)
            e il valore è una lista di dizionari di previsione.
            Formato del dizionario interno:
            {
                "sample_id": int,      # Indice del passo di rolling (0, 1, 2, ...)
                "y_test": float,     # Valore reale corrispondente
                "out_reg": float     # Valore previsto (costante per un dato sample_id)
            }
    """
    try:
        # 1. Estrai i parametri dall'dizionario di configurazione
        freq="d"
        train_len, test_len = (exp_args[k] for k in ["train_len", "test_len"])
        fh = exp_args.get("output_len", test_len)
        fh = test_len if fh == None else fh
    except KeyError as e:
        print(f"Errore: chiave mancante in exp_args: {e}")
        return {}
    except Exception as e:
        print(f"Errore nella configurazione di exp_args: {e}")
        return {}
    # 2. Prepara il DataFrame nel formato "long"

    # Inizializza la struttura dati di output
    series_names = [col for col in dataframe.columns if col not in ['TIMESTAMP', 'ds']]
    results_by_series = {name: [] for name in series_names}
    
    # 3. Mappa il metodo stringa alla classe del modello
    model_map = {
        "CrostonClassic": CrostonClassic,
        "CrostonSBA": CrostonSBA
    }
    model_class = model_map.get(method)
    if not model_class:
        print(f"Metodo '{method}' non supportato. Scegli tra {list(model_map.keys())}.")
        return {}

    # 4. Esegui il ciclo di rolling forecast
    num_rolling_steps = test_len - fh + 1
    df_long = wide_to_long(dataframe, start_date="1700-01-01", freq="D")
    for i in range(num_rolling_steps):
        print(f"Rolling step {i+1}/{num_rolling_steps} (sample_id: {i})...")
        
        current_train_len = train_len + i
        
        # Dati di addestramento per questa finestra
        df_train_window = df_long.groupby('unique_id').head(current_train_len)
        
        # Inizializza il modello e calcola il forecast
        sf = StatsForecast(models=[model_class()], freq=freq)
        forecast_df = sf.forecast(df=df_train_window, h=fh)

        # Dati reali (ground truth) corrispondenti a questa previsione
        start_idx = current_train_len
        end_idx = current_train_len + fh
        df_test_window = df_long.groupby('unique_id').apply(lambda g: g.iloc[start_idx:end_idx]).reset_index(drop=True)
        
        # 5. Elabora e formatta i risultati per questo step
        for series_name in series_names:
            # Filtra i dati per la serie corrente
            forecast_series = forecast_df[forecast_df['unique_id'] == series_name]
            test_series = df_test_window[df_test_window['unique_id'] == series_name]

            # Il valore previsto è costante per l'intero orizzonte fh
            predicted_value = forecast_series[method].iloc[0]

            # Crea un dizionario per ogni punto nell'orizzonte di previsione
            for _, row in test_series.iterrows():
                result_point = {
                    "sample_id": i,  # Indice del passo di rolling
                    "y_test": float(row['y']),
                    "out_reg": float(predicted_value)
                }
                results_by_series[series_name].append(result_point)

    return results_by_series