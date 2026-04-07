from misc.dataload import ds_loader
from models.croston import croston, croston_sba
from models.tirex_wrapper import one_shot_forecast as tirex_wrapper
from models.xgboost_wrap import xgb_wrapper
from models.npts import npts_forecast 
from models.transformer import train_infer_parallel as dt_net
from models.dual_mlp import train_infer_parallel as dual_mlp
from models.recurrent import train_infer_parallel as dual_lstm
import importlib
import json
import pandas as pd
from copy import deepcopy
from datetime import datetime
from pprint import pprint
from pathlib import Path
import argparse
from math import floor
from misc.metrics import rmsse_multi
from utils import limit_columns, dict_to_df
import  os
import secrets
import shutil
import sys
from collections import defaultdict
parser = argparse.ArgumentParser(description="Args")


parser.add_argument("--exp_name", type=str, default="our_setup", required=False,
                    help="exp_name")

parser.add_argument("--foldername", type=str, default=str(secrets.token_hex(3)), required=False,
                    help="foldername")

parser.add_argument("--dataset", type=str, required=False , nargs="+",
                    help="Dataset names allowed")


parser.add_argument("--zratio", type=str, required=False, nargs="+",
                    help="Zero percentages allowed")

parser.add_argument(
    "--customs",
    nargs="+",
    action="append",
    metavar="CUSTOM",
    help="Uso: --customs <key1> <key2> <value1> [value2 ...]"
)

parser.add_argument("--num_procs", type=int, required=False,
                    help="Parallelism", default=3)

parser.add_argument("--limit", type=int, required=False,
                    help="limit columns num")

parser.add_argument("--models", type=str, required=False, nargs="+",
                    help="Specify models. If not, run all")

args = parser.parse_args()


def auto(v: str):
    lv = v.lower()
    if lv in ("true", "false"):
        return lv == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v

customs = defaultdict(dict)

if args.customs:
    for entry in args.customs:
        if len(entry) < 3:
            raise ValueError(
                "Ogni --param richiede 2 chiavi e almeno 1 valore"
            )

        k1, k2, *vals = entry
        vals = [auto(v) for v in vals]

        customs[k1][k2] = vals if len(vals) > 1 else vals[0]

timestamp_str = f'{args.foldername}__{datetime.now().strftime("%Y_%m_%d")}'

MODELS={
    "npts":npts_forecast, 
    "croston":croston, 
    "croston_sba":croston_sba, 
    "dual_mlp":dual_mlp,
}

MODELS_OUR={
    "tirex":tirex_wrapper,
    "xgboost":xgb_wrapper,
    "npts":npts_forecast, #GLUONTS
    "croston":croston, # LORO TSINTERMITTENT, NOI  STATSFORECAST
    "croston_sba":croston_sba, # LORO TSINTERMITTENT, NOI  STATSFORECAST
    "dual_mlp":dual_mlp,
    "dual_transf":dt_net,
    "dual_lstm":dual_lstm
}


def our_setup():
    models_to_test=list(MODELS_OUR.keys())
    rootres=f'our_setup/{timestamp_str}'
    Path(rootres).mkdir(parents=True, exist_ok=True)
    src = "our_setup/hyperparameters.json"
    dst = f"{rootres}/model_configs.json"
    log_file = open(f"{rootres}/forecasting.log", "w", encoding="utf-8")

    sys.stdout = log_file
    sys.stderr = log_file
    print("###--- ARGS ---###")
    pprint(args)
    pprint("####---------####\n\n\n")
    shutil.copy(src, dst)
    if args.models:
        models_to_test = list(set(models_to_test) & set(args.models)) #intersezione
    
    limit = args.limit if args.limit else None
    train_ratio=0.8
    validation_ratio=0.0
    test_ratio=1-train_ratio-validation_ratio

    for path_dataset, dataset_name, zi_rate, algo in ds_loader():
        if args.dataset:
            if dataset_name not in args.dataset:continue

        if args.zratio:
            if zi_rate not in args.zratio:continue


        df=pd.read_csv(path_dataset)  # o 'latin1', 'ISO-8859-1'
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
        dataframe_no_ts = deepcopy(df.drop(columns=["ds", "TIMESTAMP"], errors="ignore"))
        dataframe_no_ts = deepcopy(df.select_dtypes(include="number").loc[:, lambda x: (x >= 0).all()])
        cols = dataframe_no_ts.columns
        n_cols = len(cols)

        if not limit or limit <= 0 or limit >= n_cols:
            target_data=deepcopy(dataframe_no_ts)
        else:
            target_data = limit_columns(dataframe_no_ts,limit)
                # se arrivi a fine colonne e non trovi nulla → non appendere nulla
        for model_name, model in MODELS_OUR.items():
            if model_name not in models_to_test:continue
            hyperpars={} #MODEL/DATASET HYPERPARAMETERS
            with open(f"our_setup/hyperparameters.json", "r", encoding="utf-8") as file:
                temp = json.load(file)
                hyperpars=temp.get(model_name).get(dataset_name)
            if customs[model_name]:
                hyperpars={**hyperpars,**customs[model_name]}
                pprint(hyperpars)
            train_len = int(floor(train_ratio*len(target_data)))-1
            validation_len=0
            if validation_ratio>0:
                validation_len = int(floor(validation_ratio*len(target_data)))-1

            test_len=len(target_data)-train_len-validation_len
            hyperpars['train_len']=train_len
            hyperpars['test_len']=test_len
            hyperpars['valid_len']=validation_len
            hyperpars['log_path']=f"{rootres}/forecasting.log"

            results = model(target_data, exp_args=hyperpars)
            combined_df = pd.concat(
                [pd.DataFrame(rows).assign(article=key) for key, rows in results.items() if rows],
                ignore_index=True
            )

            results_root = f"{rootres}/{model_name}/{algo}/{zi_rate}/{dataset_name}"
            Path(results_root).mkdir(parents=True, exist_ok=True)
            combined_df.to_csv(f'{results_root}/{str(dataset_name)}_class.csv')


def replicate_survey_setup():
    results={}
    rootres=f'survey_replicate/{timestamp_str}'
    #REPLICATE RESULTS OF:
    # SOURCE https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9533963
    scores={}
    datasets={
        "parts":{
            "path":"datasets/survey/parts.csv",
            "train_len":41,
            "test_len":9,
            "freq":"MS",
            },# RMSSE ORIG 0.983, sperimentale 0.986 ------>OK
        "m5":{
            "path":"datasets/survey/m5_preprocessed_clean.csv",
            "train_len":750,
            "test_len":28,
            "freq":"D",
            },# RMSSE ORIG 1.015, sperimentale 1.08 ------>OK
    }
    models_to_test=list(MODELS.keys())
    if args.models:
        models_to_test = list(set(models_to_test) & set(args.models)) #intersezione

    limit = args.limit+1 if args.limit else None

    for dataset_name, data_args in datasets.items():
        if args.dataset:
            if dataset_name!=args.dataset:continue
        dataframe=pd.read_csv(data_args['path']).drop(columns=["ds", "TIMESTAMP"], errors="ignore")
        
        if not limit or limit <= 0 or limit >= len(dataframe.columns):
            target_data = deepcopy(dataframe)
        else:
            target_data = limit_columns(dataframe,limit)
        for model_name in models_to_test:
            hyperpars={} #MODEL/DATASET HYPERPARAMETERS

            with open(f"survey_replicate/hyperparameters.json", "r", encoding="utf-8") as file:
                temp = json.load(file)
                hyperpars=temp.get(model_name).get(dataset_name)
            hyperpars['log_path']=f"{rootres}/forecasting.log"
            print(f"-----> TESTING:\nDATASET: {dataset_name}\nMODEL: {model_name}")
            exp_args={**data_args, **hyperpars}
            if customs[model_name]:
                exp_args={**exp_args**customs[model_name]}
            #exp_args["forecast_horizon"]=4#DEBUG
            results[(model_name,dataset_name)]=MODELS.get(model_name)(target_data, exp_args)
            df = dict_to_df(results[(model_name,dataset_name)])
            train_data=target_data.head(data_args.get("train_len"))
            scores[(model_name,dataset_name)] = rmsse_multi(train_data=train_data, results=df)
            os.makedirs(f'{rootres}/{model_name}/{dataset_name}/', exist_ok=True)
            df.to_csv(f'{rootres}/{model_name}/{dataset_name}/{model_name}_{dataset_name}.csv')
            with open(f"{rootres}/results_RMSSE.json", "w", encoding="utf-8") as f:
                strkeys={str(k):v for k,v in scores.items()}
                json.dump(strkeys, f, indent=4)


def model_sanity_check():
    models_to_test=list(MODELS_OUR.keys())
    if args.models:
        models_to_test = list(set(models_to_test) & set(args.models)) #intersezione

    for model in args.models:
        mod = importlib.import_module(f"models.{model}")
        sanity_check = getattr(mod, "sanity_check")
        sanity_check()

experiments={
    "our_setup":our_setup,
    "replicate_survey_setup":replicate_survey_setup,
    "model_sanity_check":model_sanity_check
}
    


if __name__ == "__main__":
    # opzionale: se altrove non usi get_context, puoi fissare globalmente:
    # try:
    #     mp.set_start_method("spawn", force=True)
    # except RuntimeError:
    #     pass
    experiments[args.exp_name]()


