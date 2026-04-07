import pandas as pd
import os
import numpy as np
from utils import get_all_files_dict
from scipy.stats import binom 
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pprint import pprint
import pandas as pd
import numpy as np
from scipy.stats import wasserstein_distance


def rate_min(P, alpha=0.05, p0=0.5):
    """
    Calcola il TPR minimo tale che il test binomiale (one-sided, >p0)
    sia significativo a livello alpha, usando scipy (stabile anche per grandi P).
    """
    for k in range(P + 1):
        pval = binom.sf(k - 1, P, p0)  # P(X >= k)
        if pval < alpha:
            return k / P#, k, pval
    return None#, None, None


def is_promoted(result_df, th=0.5, loose=None, binomial_min=False, conditional=False, listres=False):
    articles = list(set(result_df['article']))
    total=len(articles)
    passed=0
    controlled=0 #debug var
    tprtnr=[]
    scores=[]
    rmse=None
    tpr_avg,tnr_avg=0,0
    nz_rmse=None
    mean_tuple=(None,None)
    wass_tail=None
    delta_zero=None
    result_per_series=None
    if listres:
        result_per_series={article:{} for article in articles} 
    #result_df["out_reg"] = result_df["out_reg"].values * 0

    if "out_cls_prob" in result_df.columns and  "out_reg" in result_df.columns and conditional:
        match conditional:
            case "weight":
                result_df["out_reg"] = (result_df["out_cls_prob"] * result_df["out_reg"])
            case "cut":
                result_df["out_reg"] = np.where(result_df["out_cls_prob"] < th, 0,result_df["out_reg"])

    #QUI CALCOLO WASS DISTANCE
    if "out_reg" in result_df.columns:
        kscol1 = result_df["y_test"].dropna()
        
        kscol2 = np.where(result_df["out_cls_prob"] < th, 0,result_df["out_reg"].dropna()) if "out_cls_prob" in result_df.columns else result_df["out_reg"].dropna()
        #x_wass = np.asarray(kscol1)
        #y_wass = np.asarray(kscol2)
        # 1) Wasserstein sulla coda (valori > 0)
        x_pos = kscol1[kscol1 > 0]
        y_pos = kscol2[kscol2 > 0]

        wass_tail = wasserstein_distance(x_pos, y_pos)
        #mask = (x_wass != 0) | (y_wass != 0)

        #wass_tail = wasserstein_distance(x_wass[mask], y_wass[mask])
        y = result_df["y_test"].to_numpy(dtype=float)
        y_hat = result_df["out_reg"].to_numpy(dtype=float)
        rmse = np.sqrt(np.mean((y - y_hat) ** 2))
        mask = y != 0
        nz_rmse = np.sqrt(np.mean((y[mask] - y_hat[mask]) ** 2))
        if listres:
            for article in articles:
                filtered_by_art = result_df[result_df['article'] == article]
                kscol1 = filtered_by_art["y_test"].dropna()
        
                kscol2 = np.where(filtered_by_art["out_cls_prob"] < th, 0,filtered_by_art["out_reg"].dropna()) if "out_cls_prob" in filtered_by_art.columns else filtered_by_art["out_reg"].dropna()
                #x_wass = np.asarray(kscol1)
                #y_wass = np.asarray(kscol2)
                # 1) Wasserstein sulla coda (valori > 0)
                x_pos = kscol1[kscol1 > 0]
                y_pos = kscol2[kscol2 > 0]
                if len(x_pos) == 0 or len(y_pos) == 0:
                    continue
                wass_tail = wasserstein_distance(x_pos, y_pos)
                #mask = (x_wass != 0) | (y_wass != 0)

                #wass_tail = wasserstein_distance(x_wass[mask], y_wass[mask])
                y = filtered_by_art["y_test"].to_numpy(dtype=float)
                y_hat = filtered_by_art["out_reg"].to_numpy(dtype=float)
                rmse = np.sqrt(np.mean((y - y_hat) ** 2))
                mask = y != 0
                nz_rmse = np.sqrt(np.mean((y[mask] - y_hat[mask]) ** 2))
                result_per_series[article]['nz_rmse']=float(nz_rmse)
                result_per_series[article]['rmse']=float(rmse)
                result_per_series[article]['wass_tail']=float(wass_tail)

            


        

    if "out_cls_prob" in result_df.columns:
        kscol1 = result_df["y_test"].dropna()
        kscol2 = np.where(result_df["out_cls_prob"] < th, 0, 1)
        p0_true = np.mean(kscol1 == 0)
        p0_pred = np.mean(kscol2 == 0)
        delta_zero = f'{float(p0_pred)} (pred)/ {float(p0_true)} (pred)'
        for article in articles:
            controlled+=1
            filtered_by_art = result_df[result_df['article'] == article]
            true_classes = filtered_by_art['y_test'].apply(lambda x: 1 if x > 0 else 0).tolist()
            pred_classes = (filtered_by_art['out_cls_prob'] >= th).astype(int).tolist()
            TP = sum([gt & pred for gt, pred in zip(true_classes, pred_classes)])
            TN = sum([(not gt) & (not pred) for gt, pred in zip(true_classes, pred_classes)])
            FP = sum([(not gt) & pred for gt, pred in zip(true_classes, pred_classes)])
            FN = sum([gt & (not pred) for gt, pred in zip(true_classes, pred_classes)])
            if (TP+FN)==0 or (TN+FP)==0:
                total-=1
                continue
            TPR = TP/(TP+FN)
            TNR = TN/(TN+FP)
            tprmin=tnrmin=0.6
            if binomial_min:
                tprmin=rate_min(TP)
                tnrmin=rate_min(TN)
            if not tprmin or not tnrmin:
                total-=1
                continue
            tprtnr.append((tprmin,tnrmin))
            if TPR>=tprmin and TNR>=tnrmin:passed+=1
            scores.append({
                "article":article,
                "TPR":TPR,
                "TNR":TNR
            })
            if listres:
                result_per_series[article]['TPR']=float(TPR)
                result_per_series[article]['TNR']=float(TNR)
                kscol1 = filtered_by_art["y_test"].dropna()
                kscol2 = np.where(filtered_by_art["out_cls_prob"] < th, 0, 1)
                p0_true = np.mean(kscol1 == 0)
                p0_pred = np.mean(kscol2 == 0)
                delta_zero = f'{float(p0_pred)} (pred)/ {float(p0_true)} (pred)'
                result_per_series[article]['delta_zero']=delta_zero

        #tupla minimi
        tpr_avg = sum(d["TPR"] for d in scores) / len(scores)
        tnr_avg = sum(d["TNR"] for d in scores) / len(scores)
        mean_tuple = tuple(np.mean(tprtnr, axis=0))
    wass={"wass_tail":wass_tail,"delta_zero": delta_zero}
    return (passed,total, rmse, nz_rmse, wass, tpr_avg,tnr_avg,*mean_tuple,result_per_series)



def test_classresults_parallel(args, max_workers=10):
    """
    Versione parallelizzata di test_classresults usando ThreadPoolExecutor.
    Esegue in parallelo ilparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir) ciclo che legge i CSV e calcola is_promoted.
    """
    rootf= args.rootf
    conditional= args.cond
    listres= args.listres
    print("START EVALUATION")
    print(f"MAX WORKERS: {max_workers}")
    print("FILES:")
    files = get_all_files_dict(rootf)
    pprint(files)
    results = {}
    def worker(item):
        path, meta = item
        # Logging/DEBUG come nell'originale
        df = pd.read_csv(path)  # FOR DEBUG
        passed, total, rmse, nz_rmse, wass, tpr_avg,tnr_avg, tprmin, tnrmin, result_per_series = is_promoted(df, conditional=conditional, listres=listres)
        key = (meta['model'], meta['dataset_name'], meta['zi_rate'])
        value = {
            "passed": passed,
            "total": total,
            "tpr_avg":tpr_avg,
            "tnr_avg":tnr_avg,
            #"scores":scores,
            "tprmin": tprmin,
            "tnrmin": tnrmin,
            "rmse":rmse,
            "nz_rmse":nz_rmse,
            "wass":wass,
            "result_per_series":result_per_series
        }
        return key, value, meta, path

    # Esegui in pool di thread (I/O-bound: read_csv)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(worker, item): item for item in files.items()}
        for fut in as_completed(futures):
            try:
                key, value, meta, path = fut.result()
                results[key] = value
                d_str = {str(k): v for k, v in results.items()}

    # Scrive il file JSON come nell'originale
                os.makedirs(rootf, exist_ok=True)
                out_path = f"{rootf}/classresult.json"
                print(f"\nProcessed: {key}")
                print(f"Result: {value}")
                print(meta)
                with open(out_path, "w") as f:
                    json.dump(d_str, f, indent=2)
            except Exception as e:
                path, meta = futures[fut]
                print(f"Errore durante l'elaborazione di {path} ({meta}): {e}")

    # Serializza le chiavi tuple in stringhe per JSON
    

    return results, out_path

if __name__ == "__main__":
    test_classresults_parallel()

