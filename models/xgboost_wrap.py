import numpy as np
import multiprocessing as mp
from torch.utils.data import DataLoader
from misc.dataload import TimeSeriesForecastingDataset
from pandas import DataFrame
from xgboost import XGBClassifier
from sklearn.multioutput import MultiOutputClassifier

# ==============================================================================
# 1. Funzione Worker (Eseguita da ogni processo separato)
# ==============================================================================
def _train_predict_xgb_col(args):
    (
        col_name, series_data, 
        train_len, test_len, input_len, output_len, 
        xgb_params
    ) = args

    # --- 1. Preparazione Dati ---
    train_data = series_data.iloc[:train_len]
    
    # Controllo preventivo: se la serie è tutta 0, inutile fare dataset/dataloader
    if (train_data == 0).all():
        # Creiamo risultati "tutto zero" finti per il test set
        test_start = train_len - input_len
        if test_len is None:
            n_test_samples = len(series_data) - test_start - input_len + 1 # approssimativo
            # Recuperiamo la lunghezza esatta dal test loop dopo, 
            # ma qui facciamo prima a far scorrere il dataloader vuoto o gestire il ritorno.
            pass 
            # Più semplice: continuiamo il flusso normale ma saltiamo il fit
        
    train_dataset = TimeSeriesForecastingDataset(train_data, input_len, output_len)
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)

    if test_len is None:
        test_data = series_data.iloc[train_len - input_len:]
    else:
        test_data = series_data.iloc[train_len - input_len : train_len + test_len]
    
    if len(test_data) <= input_len:
         return col_name, []

    test_dataset = TimeSeriesForecastingDataset(test_data, input_len, output_len)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # --- 2. Costruzione X_train, Y_train ---
    X_list = []
    Y_list = []
    
    for x_batch, y_batch in train_dataloader:
        x_np = x_batch.detach().cpu().numpy()
        y_np = y_batch.detach().cpu().numpy()
        
        y_raw = y_np[:, :, 0]
        # PULIZIA ESTREMA:
        # 1. NaN -> 0
        y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
        # 2. Qualsiasi cosa > 1e-6 diventa 1, il resto 0.
        y_binary = (y_raw > 1e-6).astype(int)

        X_list.append(x_np)
        Y_list.append(y_binary)

    if not X_list:
        return col_name, []

    X_train = np.concatenate(X_list, axis=0)
    Y_train = np.concatenate(Y_list, axis=0)

    # --- 3. Training ---
    results_column = []
    
    # CHECK SALVAVITA: Controlliamo quante classi ci sono
    unique_classes = np.unique(Y_train)
    
    model = None
    constant_prediction = None
    
    if len(unique_classes) < 2:
        # CASO MONO-CLASSE (es. tutti zeri)
        # XGBoost crasherà con "base_score must be in (0,1)"
        # Quindi NON alleniamo, ma prepariamo una risposta costante.
        constant_prediction = float(unique_classes[0]) # 0.0 o 1.0
    else:
        # CASO NORMALE: Ci sono sia 0 che 1
        current_params = xgb_params.copy()
        current_params['n_jobs'] = 1
        
        # Se usi GPU, assicurati che i dati siano puliti, ma qui li abbiamo puliti sopra.
        # Consiglio sempre 'hist' (CPU) per stabilità su 5000 colonne, 
        # ma se vuoi GPU lascia i tuoi params.
        
        try:
            base_clf = XGBClassifier(**current_params)
            model = MultiOutputClassifier(base_clf)
            model.fit(X_train, Y_train)
        except Exception as e:
            print(f"[{col_name}] FIT ERROR: {e}")
            return col_name, []

    # --- 4. Inferenza ---
    for sample_id, (x_test_batch, y_test_batch) in enumerate(test_dataloader):
        y_test_vals = y_test_batch[0, :, 0].detach().cpu().numpy().tolist()
        
        if model is not None:
            # Abbiamo un modello allenato
            x_test_np = x_test_batch.detach().cpu().numpy()
            raw_preds = model.predict_proba(x_test_np)
            
            out_cls_prob = []
            for step_pred in raw_preds:
                # step_pred: (n_samples, n_classes)
                if step_pred.shape[1] > 1:
                    out_cls_prob.append(float(step_pred[0, 1]))
                else:
                    # Se per qualche motivo il modello interno ha visto solo una classe
                    # (può succedere in sotto-alberi o casi limite)
                    # controlliamo quale classe c'è
                    if step_pred.shape[1] == 1:
                         # Se predict_proba restituisce solo 1 colonna, bisogna capire se è classe 0 o 1
                         # Di solito sklearn gestisce questo, ma per sicurezza:
                         out_cls_prob.append(0.0) 
                    else:
                         out_cls_prob.append(0.0)
        else:
            # Caso Mono-Classe: restituiamo il valore costante (es. 0.0)
            # Ripetiamo la costante per ogni step temporale (output_len)
            out_cls_prob = [constant_prediction] * len(y_test_vals)

        for i, val in enumerate(y_test_vals):
            results_column.append({
                "sample_id": sample_id,
                "out_cls_prob": out_cls_prob[i],
                "y_test": val
            })
            
    return col_name, results_column

# ==============================================================================
# 2. Wrapper Principale (Orchestrator)
# ==============================================================================
def xgb_wrapper(target_data: DataFrame, exp_args):
    """
    Versione parallelizzata che mantiene la stessa firma e output.
    """
    # Estrazione parametri comuni
    train_len = exp_args.get("train_len")
    test_len = exp_args.get("test_len")
    output_len = exp_args.get("output_len")
    input_len = exp_args.get("input_len")
    
    # Definizione parametri XGBoost
    if exp_args.get("xgb_params", None) is None:
        xgb_params = dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            objective="binary:logistic",
            tree_method="hist",   # O 'gpu_hist' se hai versioni vecchie
            device="cuda",        # Obbligatorio per XGBoost > 1.6
            n_jobs=1              # Fondamentale
        )
    else:
        xgb_params = exp_args["xgb_params"]

    # Preparazione lista argomenti per ogni processo
    # Passiamo solo la Series relativa alla colonna per minimizzare l'overhead di memoria
    jobs = []
    for col_name in target_data.columns:
        jobs.append((
            col_name, 
            target_data[col_name],  # Passiamo la singola series
            train_len, test_len, input_len, output_len, 
            xgb_params
        ))

    # Numero di processi paralleli (usa tutti i core disponibili o un numero fisso)
    n_workers = 16 
    
    print(f"Avvio su GPU con contesto 'spawn' e {n_workers} workers...", flush=True)

    # 3. Usa 'spawn' invece del default
    ctx = mp.get_context("spawn") 
    
    results_all = {}
    counter=0
    with ctx.Pool(processes=n_workers) as pool:
        for col_name, res_list in pool.imap_unordered(_train_predict_xgb_col, jobs):
            counter+=1
            print(f"PROCESSING COLUMN {counter}/{len(target_data.columns)} ")
            results_all[col_name] = res_list

    return results_all