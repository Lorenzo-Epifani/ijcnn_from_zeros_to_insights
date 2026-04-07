import pandas as pd
import numpy as np
import torch
from tirex import load_model, ForecastModel
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_dict_by_column(result_by_samples ):
    if not result_by_samples:
        return {}

    # Prendo le colonne da un dataframe qualsiasi (sono tutte uguali, come dici tu)
    first_tensor, first_df = result_by_samples[0]
    cols = list(first_df.columns)

    # Accumulatori: per ogni colonna, lista di chunk (df) da concatenare
    chunks_by_col = {c: [] for c in cols}

    for sample_id, (out_reg_tensor, y_test_df) in enumerate(result_by_samples):
        # out_reg_tensor -> numpy (gestisce torch o numpy/array-like)
        if hasattr(out_reg_tensor, "detach"):  # torch.Tensor
            out_np = out_reg_tensor.detach().cpu().numpy()
        else:
            # numpy array o array-like
            out_np = np.asarray(out_reg_tensor)
        out_np = np.asarray(out_np)

        if out_np.ndim == 1:
            # caso A: 1 riga, J colonne -> (J,) => (1, J)
            if out_np.shape[0] == len(cols):
                out_np = out_np.reshape(1, -1)
        # Controlli di coerenza (facoltativi ma utili)
        if list(y_test_df.columns) != cols:
            raise ValueError(f"Le colonne del dataframe al sample_id={sample_id} non corrispondono.")
        #print("OIUT_NP SHAPE")
        #print( out_np.shape)
        #if (
        #    (out_np.ndim == 1 and len(cols) != 1)
        #    or
        #    (out_np.ndim > 1 and (out_np.shape[1] != len(cols) or out_np.shape[0] != len(y_test_df)))
        #):raise ValueError(
        #        f"Shape mismatch al sample_id={sample_id}: "
        #        f"tensor {out_np.shape} vs df {y_test_df.shape}"
        #    )

        # Per ogni colonna, creo il chunk e lo aggiungo
        for j, col in enumerate(cols):
            for sample_index in range(len(y_test_df)):
                chunk = {
                    "sample_id": sample_id,
                    "y_test": y_test_df[col].to_numpy(dtype=float)[sample_index],
                    "out_reg": out_np[:, j].astype(float)[sample_index],
                }
                chunks_by_col[col].append(chunk)

    # Concateno i chunk per ottenere un DF finale per colonna
    #out_dict = {col: pd.concat(chunks_by_col[col], ignore_index=True) for col in cols}
    return chunks_by_col

def tirex_run(data, output_len=9, model=load_model("NX-AI/TiRex")):
    quantiles, mean = model.forecast(context=data.T, prediction_length=output_len)
    return mean.T
# =======================
# FUNZIONE PRINCIPALE
# =======================
def one_shot_forecast(dataframe, exp_args):
    # Hyperparametri default modello
    print("START TIREX FORECASTING ")
    model: ForecastModel = load_model("NX-AI/TiRex")
    #quantiles, mean = model.forecast(context=data, prediction_length=64)

    hyper_keys=("input_len","output_len")
    hyper_def=[730, 30]
    input_len, output_len = (
        exp_args.get(k, hyper_def[i]) for i,k in enumerate(hyper_keys)
    )
    #Altri iperparametri, dati e concorrenza
    train_l = int(exp_args.get("train_len"))
    test_l = int(exp_args.get("test_len"))
    valid_l = int(exp_args.get("valid_len",0))
    columns_all = dataframe.select_dtypes(include="number").columns.tolist()
    results_by_samples=[]
    for _i in range(test_l-output_len):
        print(f"FORECASTING {_i+1}/{test_l-output_len} SAMPLE")
        ith_input =dataframe.iloc[train_l-input_len+_i:train_l+_i]
        ith_input_ten  =torch.tensor(ith_input.to_numpy(), dtype=torch.float32, device=device)
        y_hat_ith = tirex_run(ith_input_ten, output_len=output_len)
        y_ground_truth_ith=dataframe.iloc[train_l+_i:train_l+_i+output_len]
        results_by_samples.append([y_hat_ith, y_ground_truth_ith])
    print(f"SAVING_DATA...")
    result_dict = build_dict_by_column(results_by_samples)

    return result_dict

if __name__=="__main__":
    dataframe = pd.read_csv("./models/for_sanity_check.csv", index_col=None)
    exp_args={
        "input_len":365,
        "output_len":5,
        "train_len":1500,
        "test_len":len(dataframe)-1500
    }
    one_shot_forecast(dataframe,exp_args)
