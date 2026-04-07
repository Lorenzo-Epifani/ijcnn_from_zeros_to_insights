import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from misc.dataload import TimeSeriesForecastingDataset
import os
import multiprocessing as mp
from models.utils import _init_worker_logging

SCALING=1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    

    

import torch
import torch.nn as nn
from typing import List, Type, Optional, Tuple
import torch
import torch.nn as nn
from typing import Optional, Tuple, Type, List

class LSTMBackbone(nn.Module):
    """
    Backbone LSTM che produce un embedding per sample: (B, hidden_size).
    Accetta x: (B, L) o (B, L, C)
    """
    def __init__(
        self,
        input_len: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        in_dim=1,
        dropout: float = 0.0,
        bidirectional: bool = False,
        layernorm: bool = True,
        pooling: str = "last",   # "last" | "mean"
    ):
        super().__init__()
        self.input_len = input_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.pooling = pooling

        # LSTM dropout funziona solo se num_layers > 1
        lstm_dropout = float(dropout) if num_layers and num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.out_norm = nn.LayerNorm(out_dim) if layernorm else nn.Identity()
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (B, L, 1)
        elif x.dim() != 3:
            raise ValueError(f"Expected x (B,L) or (B,L,C), got {tuple(x.shape)}")

        y, _ = self.lstm(x)  # (B, L, H*)

        if self.pooling == "mean":
            emb = y.mean(dim=1)   # (B, H*)
        else:
            emb = y[:, -1, :]     # (B, H*)

        return self.out_norm(emb)


class DualLSTMNet(nn.Module):
    """
    - due rami LSTM paralleli (reg/cls)
    - feature fusion via MLP se feat_fusion > 4
    - output fusion via MLP (come prima) se out_fusion >= 4

    forward(x) -> (out_reg, out_cls_logits) entrambi (B, output_len)
    """
    def __init__(
        self,
        input_len: int = 730,
        output_len: int = 30,

        # LSTM hparams
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        layernorm: bool = True,
        pooling: str = "last",

        # fusion
        feat_fusion: Optional[int] = None,  # se >4 abilita MLP sulle features
        out_fusion: Optional[int] = None,   # se >=4 abilita MLP sulle uscite

        # attivazione MLP
        f_act: Type[nn.Module] = nn.ReLU,

        # compat (ignorati ma accettati)
        mixing: Optional[int] = None,       # se vuoi, puoi mapparlo a out_fusion nel chiamante
        feat_mixing: Optional[int] = None,  # idem -> feat_fusion
    ):
        super().__init__()
        self.input_len = input_len
        self.output_len = output_len

        self.reg_backbone = LSTMBackbone(
            input_len=input_len,
            in_dim=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            layernorm=layernorm,
            pooling=pooling,
        )
        self.cls_backbone = LSTMBackbone(
            input_len=input_len,
            in_dim=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            layernorm=layernorm,
            pooling=pooling,
        )

        feat_dim = self.reg_backbone.out_dim  # = cls_backbone.out_dim

        self.reg_head = nn.Linear(feat_dim, output_len)
        self.cls_head = nn.Linear(feat_dim, output_len)  # logits

        # --- FEATURE FUSION (MLP) ---
        # supporta anche alias feat_mixing
        self.feat_fusion = int(feat_fusion if feat_fusion is not None else (feat_mixing if feat_mixing is not None else 0))
        if self.feat_fusion > 4:
            self.feat_mix = nn.Sequential(
                nn.Linear(2 * feat_dim, self.feat_fusion),
                f_act(),
                nn.Linear(self.feat_fusion, 2 * feat_dim),
            )
        else:
            self.feat_mix = None

        # --- OUTPUT FUSION (MLP) ---
        # supporta anche alias mixing
        self.out_fusion = int(out_fusion if out_fusion is not None else (mixing if mixing is not None else 0))
        if self.out_fusion >= 4:
            self.out_mix = nn.Sequential(
                nn.Linear(2 * output_len, self.out_fusion),
                f_act(),
                nn.Linear(self.out_fusion, 2 * output_len),
            )
        else:
            self.out_mix = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() not in (2, 3):
            raise ValueError(f"Expected x (B,L) or (B,L,C), got {tuple(x.shape)}")
        if x.dim() == 2 and x.size(1) != self.input_len:
            raise ValueError(f"Expected x with shape (B,{self.input_len}), got {tuple(x.shape)}")

        emb_reg = self.reg_backbone(x)  # (B, F)
        emb_cls = self.cls_backbone(x)  # (B, F)

        if self.feat_mix is not None:
            z = torch.cat([emb_reg, emb_cls], dim=-1)  # (B, 2F)
            z = self.feat_mix(z)                       # (B, 2F)
            emb_reg, emb_cls = torch.split(z, emb_reg.size(-1), dim=-1)

        out_reg = self.reg_head(emb_reg)  # (B, output_len)
        out_cls = self.cls_head(emb_cls)  # (B, output_len) logits

        if self.out_mix is not None:
            z = torch.cat([out_reg, out_cls], dim=-1)  # (B, 2*out)
            z = self.out_mix(z)
            out_reg, out_cls = torch.split(z, self.output_len, dim=-1)

        return out_reg, out_cls

    @staticmethod
    def _set_requires_grad(module: nn.Module, flag: bool):
        for p in module.parameters():
            p.requires_grad_(flag)

    def reg_grad_on(self):
        self._set_requires_grad(self.reg_backbone, True)
        self._set_requires_grad(self.reg_head, True)
        self._set_requires_grad(self.cls_backbone, False)
        self._set_requires_grad(self.cls_head, False)

        if self.feat_mix is not None:
            self._set_requires_grad(self.feat_mix, True)
        if self.out_mix is not None:
            self._set_requires_grad(self.out_mix, True)

    def cls_grad_on(self):
        self._set_requires_grad(self.cls_backbone, True)
        self._set_requires_grad(self.cls_head, True)
        self._set_requires_grad(self.reg_backbone, False)
        self._set_requires_grad(self.reg_head, False)

        if self.feat_mix is not None:
            self._set_requires_grad(self.feat_mix, True)
        if self.out_mix is not None:
            self._set_requires_grad(self.out_mix, True)

    def all_grad_on(self):
        self._set_requires_grad(self.reg_backbone, True)
        self._set_requires_grad(self.reg_head, True)
        self._set_requires_grad(self.cls_backbone, True)
        self._set_requires_grad(self.cls_head, True)

        if self.feat_mix is not None:
            self._set_requires_grad(self.feat_mix, True)
        if self.out_mix is not None:
            self._set_requires_grad(self.out_mix, True)



# =======================
# WORKER A LIVELLO TOP-LEVEL
# =======================
def _train_one_column(args):
    """Worker che allena e testa UNA colonna in un processo separato."""
    (
        col_name, dataframe, train_l, test_l, valid_l,
        input_len, output_len,
        hidden_size, num_layers,dropout, bidirectional,
        layernorm,pooling,feat_mixing, mixing,
        lr, epochs, patience
    ) = args
    if not valid_l or not valid_l>0:
        valid_l=0

    # Usa GPU se disponibile
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)

    # Le classi DualoutNet e TimeSeriesForecastingDataset devono essere definite/importate nel main script
    global DualLSTMNet, TimeSeriesForecastingDataset

    print(f"[PID {os.getpid()}] Training on column: {col_name}", flush=True)

    # --- Dati ---
    series = dataframe[col_name]
    train_data = series.iloc[:train_l]
    zero_percentage = (series == 0).mean()
    p0 = torch.as_tensor(float(zero_percentage), device=device)

    train_dataset = TimeSeriesForecastingDataset(train_data, input_len, output_len)
    if not epochs:
        _epochs = 100_000 / max(1, len(train_dataset))
        _epochs = round(_epochs / 10) * 10
        _epochs = int(max(5, _epochs))
    else:
        _epochs = int(epochs)

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)


    if not valid_l > 0:
        # Nessuna lunghezza di val specificata → no validation
        val_data = None
    else:
        # Lunghezza di test specificata → prendi fino a train_l + test_l
        val_data = series.iloc[train_l - input_len : train_l + valid_l]
        if not (val_data != 0).any():
            print(f"[{col_name}] nothing to validate", flush=True)
            return (col_name, None)

        val_dataset = TimeSeriesForecastingDataset(val_data, input_len, output_len)
        val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)


    if test_l is None:
        # Nessuna lunghezza di test specificata → prendi fino alla fine
        test_data = series.iloc[train_l+valid_l - input_len:]
    else:
        # Lunghezza di test specificata → prendi fino a train_l + test_l
        test_data = series.iloc[train_l+valid_l - input_len : train_l+valid_l + test_l]
    if not (test_data != 0).any():
        print(f"[{col_name}] nothing to test", flush=True)
        return (col_name, None)

    test_dataset = TimeSeriesForecastingDataset(test_data, input_len, output_len)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # --- Modello COMPLETO per processo ---
    model = DualLSTMNet(
        input_len=input_len,
        output_len=output_len,
        hidden_size=64,
        num_layers=2,
        dropout=dropout,
        bidirectional=False,
        layernorm=layernorm,
        pooling=pooling,
        feat_fusion=feat_mixing,  # riuso la tua chiave
        out_fusion=mixing,        # riuso la tua chiave
    ).to(device)
    print(f"-----> -----> MODEL: <----- <-----", flush=True)
    print(f"-----> input_len: {input_len}", flush=True)
    print(f"-----> output_len: {output_len}", flush=True)
    print(f"-----> hidden_size: {hidden_size}", flush=True)
    print(f"-----> num_layers: {num_layers}", flush=True)
    print(f"-----> dropout: {dropout}", flush=True)
    print(f"-----> bidirectional: {bidirectional}", flush=True)
    print(f"-----> layernorm: {layernorm}", flush=True)
    print(f"-----> pooling: {pooling}", flush=True)
    print(f"-----> feat_mixing: {feat_mixing}", flush=True)
    print(f"-----> mixing: {mixing}", flush=True)
    
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    loss_reg = nn.MSELoss(reduction="none")
    loss_cls = nn.BCEWithLogitsLoss(reduction="none")
    class_learning = True
    reg_learning = True
    min_delta = 1e-6  # opzion
    best_cls = float("inf")
    best_reg = float("inf")
    bad_cls = 0
    bad_reg = 0
    for epoch in range(_epochs):
        if not class_learning and not reg_learning:
            print(f"EARLY STOPPING AT EPOCH: {epoch} \nCOLUMN: {col_name}")
            break
        epoch_cls_loss = 0.0
        epoch_reg_loss = 0.0
        n_batches = 0
        max_loss_r = None
        for x, y in train_dataloader:
            x, y = x.to(device), y.to(device)
            model.all_grad_on()          # <-- FIX: reset prima del forward

            y_cls = y[..., 0]   # (B, 30)
            y_reg = y[..., 1]   # (B, 30)

            out_reg, out_cls_logits = model(x)

            # pesi come nel tuo codice (esempio)
            p0 = torch.as_tensor(float((y_reg == 0).float().mean().item()), device=device)  # oppure calcolalo su serie
            weights_c = torch.where(y_cls == 0, 1 - p0, p0)
            weights_r = torch.where(y_reg == 0, torch.zeros_like(y_reg), torch.ones_like(y_reg))

            lr_ = loss_reg(out_reg, y_reg)
            lc_ = loss_cls(out_cls_logits, y_cls)

            #weighted_loss_r = (lr_ * weights_r).sum() / (weights_r.sum() + 1e-8)
            #weighted_loss_c = (lc_ * weights_c).sum() / (weights_c.sum() + 1e-8)
            weighted_loss_r = (lr_ * weights_r).sum() / (weights_r.sum() + 1e-8)
            weighted_loss_c = (lc_ * weights_c).sum() / (len(weights_c) + 1e-8)
            curr = float(weighted_loss_r.detach().item())
            if max_loss_r is None:
                max_loss_r = curr
            opt.zero_grad()

            # backward solo dei rami attivi
            if reg_learning and class_learning:
                model.reg_grad_on()
                weighted_loss_r.backward(retain_graph=True)  # serve perché fai un secondo backward
                model.cls_grad_on()
                weighted_loss_c.backward()
            elif reg_learning:
                model.reg_grad_on()
                weighted_loss_r.backward()
            elif class_learning:
                model.cls_grad_on()
                weighted_loss_c.backward()

            opt.step()
            epoch_cls_loss += float(weighted_loss_c.detach().item())
            epoch_reg_loss += float(weighted_loss_r.detach().item())
            n_batches += 1

        # medie per epoca (più stabile per early stopping)
        epoch_cls_loss /= max(n_batches, 1)
        epoch_reg_loss /= max(n_batches, 1)

        # ---- early stop per ramo: CLASS ----
        if class_learning:
            if epoch_cls_loss < best_cls - min_delta:
                best_cls = epoch_cls_loss
                bad_cls = 0
            else:
                bad_cls += 1
                if bad_cls >= patience:
                    class_learning = False  # blocca ramo classificazione

        # ---- early stop per ramo: REG ----
        if reg_learning:
            if epoch_reg_loss < best_reg - min_delta:
                best_reg = epoch_reg_loss
                bad_reg = 0
            else:
                bad_reg += 1
                if bad_reg >= patience:
                    reg_learning = False  # blocca ramo regressione
        #if (epoch % 100 == 99) or (epoch == 0):
        print(f"[{col_name}] Epoch {epoch+1}/{_epochs}, REG Loss: {epoch_reg_loss:.4f}", flush=True)
        print(f"[{col_name}] Epoch {epoch+1}/{_epochs}, CLS Loss: {epoch_cls_loss:.4f}", flush=True)
    #VALIDATION
    if val_data:
        #WIP TODO: VALIDATE
        pass

    # --- TEST ---
    model.eval()
    results = []
    with torch.no_grad():
        for i, (xtest, ytest) in enumerate(test_dataloader):
            xtest = xtest.to(device)
            out_reg, out_cls = model(xtest)
            y_np = ytest[..., 1].cpu().numpy().ravel()
            out_reg_np = out_reg.cpu().numpy().ravel()
            out_cls_prob = torch.sigmoid(out_cls).cpu().numpy().ravel()

            for y_val, r_val, c_val in zip(y_np, out_reg_np, out_cls_prob):
                results.append({
                    "sample_id": i,
                    "y_test": float(y_val),
                    "out_reg": float(r_val),
                    "out_cls_prob": float(c_val)
                })
    #return (col_name, pd.DataFrame(results))
    return (col_name, results)


# =======================
# FUNZIONE PRINCIPALE
# =======================
def train_infer_parallel(dataframe, exp_args, lr=1e-3, epochs=False):
    """
    Parallelizza per colonna usando SOLO multiprocessing.
    Ogni processo crea e carica un MODELLO COMPLETO in memoria.
    """
    # Hyperparametri default modello
    hyper_keys=("input_len", "output_len","hidden_size","num_layers","dropout","bidirectional","layernorm","pooling","feat_mixing", "mixing")
    hyper_def=[64,1,32, 2, 0.1, False, True, "last", 0,0]
    input_len, output_len,hidden_size,num_layers,dropout,bidirectional,layernorm,pooling,feat_mixing, mixing = (
        exp_args.get(k, hyper_def[i]) for i,k in enumerate(hyper_keys)
    )
    #Altri iperparametri, dati e concorrenza
    concurrent = int(exp_args.get("concurrent", 20))
    train_l = int(exp_args.get("train_len"))
    test_l = int(exp_args.get("test_len"))
    valid_l = int(exp_args.get("valid_len"))
    epochs = int(exp_args.get("epochs",False))
    patience = int(exp_args.get("patience",3))

    columns_all = dataframe.select_dtypes(include="number").columns.tolist()
    if not columns_all:
        return {}

    # Prepara lista di job
    jobs = [
        (
            col_name, dataframe, train_l, test_l, valid_l,
            input_len, output_len,
            hidden_size, num_layers,dropout, bidirectional,
            layernorm,pooling,feat_mixing, mixing,
            lr, epochs, patience
        )
        for col_name in columns_all
    ]

    print(f"Avvio {min(concurrent, len(jobs))} processi paralleli su {len(jobs)} colonne...")

    # Esecuzione in parallelo
    ctx = mp.get_context("spawn")  # 'spawn' compatibile CUDA
    result_dict = {}
    
    log_path = exp_args.get("log_path")  # oppure fisso
    with ctx.Pool(
        processes=min(concurrent, len(jobs)),
        initializer=_init_worker_logging,
        initargs=(log_path,),
        ) as pool:
        for col_name, df_res in pool.imap_unordered(_train_one_column, jobs, chunksize=1):
            #result_dict[col_name] = df_res
            result_dict[col_name] = df_res



    return result_dict


def sanity_check():
    input_len,output_len=(730,9)
    dataframe=pd.read_csv("./models/for_sanity_check.csv")
    for col in dataframe.columns:
        series = dataframe[col]
        ds = TimeSeriesForecastingDataset(series, input_len, output_len)
        x, _ = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))

        model = DualLSTMNet(input_len=input_len, output_len=output_len, mixing=8)
        model.eval()

        with torch.no_grad():
            out_reg, out_cls = model(x)

        return out_reg, out_cls
