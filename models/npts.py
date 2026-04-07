import pandas as pd
import numpy as np
from gluonts.dataset.common import ListDataset
from gluonts.model.npts import NPTSPredictor

# Workaround per compatibilità con versioni recenti di numpy
if not hasattr(np, 'bool'):
    np.bool = bool

def npts_forecast(
    dataframe,
    exp_args,
    freq="D",
    kernel_type="exponential",
    use_seasonal_model=True,
    num_samples=100,
):
    """
    Esegue un rolling forecast utilizzando il modello NPTS di GluonTS.

    NPTS è un modello non parametrico e non richiede addestramento. Per ogni passo
    di rolling, viene fornita una finestra di dati storica in crescita al predittore
    per generare un forecast di lunghezza 'forecast_horizon'.

    Args:
        dataframe (pd.DataFrame): DataFrame con colonna 'TIMESTAMP' e colonne di serie temporali.
        exp_args (dict): Dizionario di configurazione con chiavi come:
                         "train_len", "test_len", e opzionalmente "forecast_horizon".
        freq (str): Frequenza della serie temporale (es. 'D' per giorno).
        kernel_type (str): Tipo di kernel per NPTS (es. "exponential").
        use_seasonal_model (bool): Se usare il campionamento stagionale.
        num_samples (int): Numero di traiettorie da campionare per la previsione.

    Returns:
        dict[str, list[dict]]:
            Un dizionario dove ogni chiave è il nome di una serie e il valore è una
            lista di dizionari di previsione.
            Formato del dizionario interno:
            {
                "sample_id": int,      # Indice del passo di rolling (0, 1, 2, ...)
                "y_test": float,     # Valore reale corrispondente
                "out_reg": float     # Valore previsto
            }
    """
    try:
        # 1. Estrai i parametri dall'dizionario di configurazione
        train_len, test_len = (exp_args[k] for k in ["train_len", "test_len"])
        fh = exp_args.get("forecast_horizon", test_len)
    except KeyError as e:
        print(f"Errore: chiave mancante in exp_args: {e}")
        return {}
    
    # Isola le colonne delle serie temporali
    series_columns = [col for col in dataframe.columns if col != "TIMESTAMP"]
    
    # Inizializza la struttura dati di output
    results_by_series = {name: [] for name in series_columns}

    # Calcola il numero di finestre di previsione da generare
    num_rolling_steps = test_len - fh + 1

    # 2. Inizializza il predittore NPTS UNA SOLA VOLTA
    # Nota: prediction_length è l'orizzonte della singola previsione (fh)
    predictor = NPTSPredictor(
        prediction_length=fh,
        context_length=None,  # NPTS userà tutta la storia fornita
        kernel_type=kernel_type,
        use_seasonal_model=use_seasonal_model,
    )

    # 3. Itera su ogni serie temporale nel DataFrame
    for col in series_columns:
        print(f"\n--- Elaborazione serie: {col} ---")
        series = dataframe[col].to_numpy(dtype=np.float32)

        # 4. Esegui il ciclo di rolling forecast per la serie corrente
        for i in range(num_rolling_steps):
            print(f"  Rolling step {i+1}/{num_rolling_steps} (sample_id: {i})...")
            
            # Definisci la finestra di dati storica per questo passo
            current_train_len = train_len + i
            history_window_data = series[:current_train_len]

            # Crea il dataset GluonTS per la previsione
            # La data di inizio è un placeholder
            prediction_ds = ListDataset(
                [{"start": pd.Timestamp("2000-01-01"), "target": history_window_data}],
                freq=freq
            )

            # Effettua la previsione per i successivi 'fh' punti
            forecast_it = predictor.predict(prediction_ds, num_samples=num_samples)
            forecast = next(forecast_it)
            predicted_values = forecast.mean # Array di 'fh' valori previsti

            # Estrai i valori reali (ground truth) corrispondenti
            start_idx = current_train_len
            end_idx = current_train_len + fh
            y_test_values = series[start_idx:end_idx]

            # 5. Formatta i risultati e aggiungili alla struttura di output
            for j in range(fh):
                result_point = {
                    "sample_id": i,  # Indice del passo di rolling
                    "y_test": float(y_test_values[j]),
                    "out_reg": float(predicted_values[j])
                }
                results_by_series[col].append(result_point)

    return results_by_series
