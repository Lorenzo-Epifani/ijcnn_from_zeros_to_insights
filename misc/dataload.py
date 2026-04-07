from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
import torch

SCALING=1


def ds_loader():
    m5_90_100 = Path("./datasets/90_100_m5.csv")
    pw_90_100 = Path("./datasets/90_100_peakweather.csv")

    result = []
    result.append((m5_90_100, "m5_paper", 100, "selected"))
    result.append((pw_90_100, "peakweather_paper", 100, "selected"))

    return result


class TimeSeriesForecastingDataset(Dataset):
    def __init__(self, series: pd.Series, input_window: int , output_window: int):
        assert len(series) >= input_window + output_window, "Serie troppo corta"
        self.series = torch.tensor(series.values, dtype=torch.float32)
        self.input_window = input_window
        self.output_window = output_window

    def __len__(self):
        return len(self.series) - self.input_window - self.output_window + 1

    def __getitem__(self, idx):
        x = self.series[idx:idx + self.input_window]*SCALING  # shape: (365,)
        y_vals = self.series[idx + self.input_window: idx + self.input_window + self.output_window]* SCALING  # shape: (30,)
        y_class = (y_vals != 0).float()  # shape: (30,) SE 0 CLASSE 0, ALTRIMENTI 1
        y = torch.stack([y_class, y_vals], dim=1)  # shape: (30, 2)
        return x, y


if __name__ == "__main__":
    for path,name,zi,algo in ds_loader():
        #if name != "peakweather":continue
        df=pd.read_csv(path)
        print("\n\n")
        print((path,name,zi,algo))
        print(f"ROWS: {len(df)}")
        print(f"COLUMNS: {len(df.columns)}")