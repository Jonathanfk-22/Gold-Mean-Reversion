import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

start = "2000-01-01"
end = "2026-03-01"
df = yf.download(["GLD", "GC=F","SI=F"], start, end)['Close'].dropna()

df['Ratio'] = df['GC=F'] / df['SI=F']

df = df[["GLD", 'Ratio']]

ratio = df['Ratio']
gld = df['GLD']

#z score

mean = ratio.rolling(252).mean()
std = ratio.rolling(252).std()

df['z'] = (ratio-mean)/std

df['gold_ret_10d'] = gld.pct_change(10).shift(-10)

df["signal"] = 0
df.loc[df["z"] > 2, "signal"] = -1   # gold expensive vs silver
df.loc[df["z"] < -2, "signal"] = 1   # gold cheap vs silver

signal = df.groupby("signal")["gold_ret_10d"].mean()

print(signal)

df_clean = df.dropna(subset=["z", "gold_ret_10d"])

X = df_clean["z"]
y = df_clean["gold_ret_10d"]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary())

# Keep needed columns
plot_df = df[["z", "gold_ret_10d"]].dropna()

# Create figure
fig, ax1 = plt.subplots(figsize=(12,6))

# Left axis: Z-score
ax1.plot(plot_df.index, plot_df["z"], color="blue", label="Z-Score")
ax1.axhline(2, linestyle="--")
ax1.axhline(-2, linestyle="--")
ax1.axhline(0)
ax1.set_ylabel("Ratio Z-Score", color="blue")
ax1.tick_params(axis='y', labelcolor="blue")

# Right axis: Future returns
ax2 = ax1.twinx()
ax2.plot(plot_df.index, plot_df["gold_ret_10d"], color="red", label="Future 10D Gold Return")
ax2.axhline(0)
ax2.set_ylabel("Future 10-Day Gold Return", color="red")
ax2.tick_params(axis='y', labelcolor="red")

# Title
plt.title("Gold-Silver Ratio Z-Score and Future Gold Returns")

plt.show()