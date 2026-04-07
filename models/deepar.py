import pandas as pd
import numpy as np
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.deepar import DeepAREstimator

# Workaround per compatibilità con versioni recenti di numpy
# GluonTS potrebbe usare internamente np.bool che è deprecato
if not hasattr(np, 'bool'):
    np.bool = bool

def deepar_wrap(dataframe, exp_args, freq="D", epochs=10):
    """
    Esegue un rolling forecast utilizzando il modello DeepAR di GluonTS.

    Per ogni serie nel DataFrame, il modello viene addestrato su una finestra di dati
    in crescita e prevede i successivi `forecast_horizon` punti. Questo processo
    viene ripetuto per ogni passo del rolling.

    Args:
        dataframe (pd.DataFrame): DataFrame con colonna 'TIMESTAMP' e colonne di serie temporali.
        exp_args (dict): Dizionario di configurazione con chiavi come:
                         "train_len", "test_len", e opzionalmente "forecast_horizon".
        freq (str): Frequenza della serie temporale (es. 'D' per giorno, 'M' per mese).
        epochs (int): Numero di epoche per addestrare il modello ad ogni passo.

    Returns:
        dict[str, list[dict]]:
            Un dizionario dove ogni chiave è il nome di una serie e il valore è una
            lista di dizionari di previsione.
            Formato del dizionario interno:
            {
                "sample_id": int,      # Indice del passo di rolling (0, 1, 2, ...)
                "y_test": float,     # Valore reale corrispondente
                "out_reg": float     # Valore previsto (diverso per ogni punto nel forecast)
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

    # 2. Itera su ogni serie temporale nel DataFrame
    for col in series_columns:
        print(f"\n--- Elaborazione serie: {col} ---")
        series = dataframe[col].to_numpy(dtype=np.float32)

        # 3. Esegui il ciclo di rolling forecast per la serie corrente
        for i in range(num_rolling_steps):
            print(f"  Rolling step {i+1}/{num_rolling_steps} (sample_id: {i})...")

            # Definisci la finestra di addestramento corrente (in crescita)
            current_train_len = train_len + i
            train_window_data = series[:current_train_len]

            # Crea il dataset GluonTS per l'addestramento
            # La data di inizio è un placeholder, ciò che conta è la lunghezza e i valori
            training_ds = ListDataset(
                [{"start": pd.Timestamp("2000-01-01"), "target": train_window_data}],
                freq=freq
            )

            # Inizializza il modello DeepAR
            # Il modello viene ri-addestrato ad ogni passo del rolling
            estimator = DeepAREstimator(
                prediction_length=fh,          # Prevedi per l'orizzonte fh
                context_length=train_len,      # Guarda indietro di 'train_len' passi
                freq=freq,
                trainer_kwargs={"max_epochs": epochs, "accelerator": "auto"}
            )

            # Addestra il modello sulla finestra di dati corrente
            predictor = estimator.train(training_ds, num_workers=0)

            # Effettua la previsione per i successivi 'fh' punti
            forecast_it = predictor.predict(training_ds, num_samples=100) # num_samples per una stima più stabile
            forecast = next(forecast_it)
            predicted_values = forecast.mean # Array di 'fh' valori previsti

            # Estrai i valori reali (ground truth) corrispondenti
            start_idx = current_train_len
            end_idx = current_train_len + fh
            y_test_values = series[start_idx:end_idx]

            # 4. Formatta i risultati e aggiungili alla struttura di output
            for j in range(fh):
                result_point = {
                    "sample_id": i,  # Indice del passo di rolling
                    "y_test": float(y_test_values[j]),
                    "out_reg": float(predicted_values[j])
                }
                results_by_series[col].append(result_point)

    print("\nRolling forecast con DeepAR completato.")
    return results_by_series
