# Hourly Air Temperature Forecasting with RNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rick1612/lstm-temperature-forecasting/blob/main/LSTM_Temperature_Forecasting.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)

This project applies recurrent neural networks to a real forecasting problem: predicting the air temperature one hour ahead from the previous 24 hours of weather observations. We compare a **SimpleRNN** and an **LSTM** against a naive baseline, using real weather station data recorded between 2009 and 2016.

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

A **Recurrent Neural Network (RNN)** is a neural network built for sequential data. A regular feed-forward network treats each input independently. An RNN instead processes a sequence one step at a time and carries a *hidden state* from step to step, which works as a memory of what it has already seen. That makes RNNs a natural choice for text, speech, sensor readings, and time series.

Plain RNNs have trouble learning long-range dependencies because of the **vanishing gradient problem**: during backpropagation through time, gradients shrink as they travel back through many steps. **Long Short-Term Memory (LSTM)** networks solve this with a separate *cell state* and three gates:

| Gate | Role |
|---|---|
| **Forget gate** | Decides what information to drop from the cell state |
| **Input gate** | Decides what new information to store |
| **Output gate** | Decides what part of the cell state becomes the output/hidden state |

The gates let an LSTM keep useful information over many time steps. The goal of this project is to show this in practice by building, training, and comparing both architectures on a real dataset.

## 2. Case Description

**Problem:** Short-term temperature forecasting is used in many fields:
- **Agriculture:** anticipating frost or heat stress on crops
- **Energy:** predicting electricity demand for heating and cooling
- **Transportation and public safety:** early warnings for icy roads or heat waves

Air temperature is a **time series** with strong temporal structure. The temperature at a given hour depends on recent hours (the day–night cycle), the season, and other conditions such as pressure, humidity, and wind. Models that read data as a sequence, like RNN and LSTM, are well suited to learning these patterns.

**Task definition:**

> Given the last **24 hours** of weather observations (8 features per hour), predict the **air temperature (°C) one hour ahead**.

This is a supervised, univariate-output regression problem with multivariate sequence inputs:

```
Input  X : (24 time steps × 8 features)
Output y : temperature at hour t+1 (°C)
```

**Evaluation:** Models are evaluated on a held-out test period (March–December 2016) using **MAE** and **RMSE** in °C, and are compared against a **naive baseline** that assumes "the temperature one hour from now equals the temperature now."

## 3. Data Description

**Dataset:** [Jena Climate Dataset](https://www.bgc-jena.mpg.de/wetter/), recorded by the Max Planck Institute for Biogeochemistry at its weather station in Jena, Germany. We used the version packaged by TensorFlow:
`https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`

| Property | Value |
|---|---|
| Period | 1 Jan 2009 – 31 Dec 2016 |
| Original frequency | Every 10 minutes |
| Original size | 420,551 rows × 15 columns (timestamp + 14 variables) |
| After hourly resampling | 70,091 rows |

**Original variables:** pressure (mbar), temperature (°C), potential temperature (K), dew point (°C), relative humidity (%), saturation/actual/deficit vapor pressure (mbar), specific humidity (g/kg), water vapor concentration (mmol/mol), air density (g/m³), wind speed (m/s), max wind speed (m/s), wind direction (deg).

**Summary statistics of the main features (hourly data):**

| | Temperature (°C) | Pressure (mbar) | Rel. humidity (%) | Wind speed (m/s) |
|---|---|---|---|---|
| Mean | 9.45 | 989.21 | 76.01 | 2.13 |
| Std | 8.42 | 8.36 | 16.47 | 1.54 |
| Min | −22.76 | 913.60 | 13.88 | 0.00 |
| Max | 37.28 | 1015.29 | 100.00 | 14.01 |

![Temperature over time](images/eda_temperature.png)

*Top: hourly temperature over 8 years, with a clear yearly seasonal cycle. Bottom: the first 14 days, with a clear daily (day–night) cycle.*

### Preprocessing

1. **Resampling:** kept one observation per hour (every 6th row) to reduce size and noise.
2. **Cleaning:** wind speed contains invalid `-9999` values, which were replaced with `0`.
3. **Feature selection and engineering (8 features):**
   - Weather: temperature, pressure, relative humidity, wind speed
   - Cyclical time encoding: `sin`/`cos` of hour-of-day and `sin`/`cos` of day-of-year. This tells the model that 23:00 is close to 00:00 and that December is close to January.
4. **Chronological split** (no shuffling across periods, to avoid data leakage):

   | Split | Share | Period |
   |---|---|---|
   | Train | 70% | 2009-01-01 → 2014-08-05 |
   | Validation | 20% | 2014-08-05 → 2016-03-11 |
   | Test | 10% | 2016-03-11 → 2016-12-31 |

5. **Normalization:** z-score scaling using the mean and standard deviation of the **training set only**.
6. **Windowing:** sliding windows of 24 consecutive hours, each with the temperature at the following hour as its target. Batch shape: `(256, 24, 8)`.

## 4. Performance Analysis

### Models

| Model | Architecture | Trainable params |
|---|---|---|
| Naive baseline | ŷ(t+1) = T(t) | 0 |
| SimpleRNN | `SimpleRNN(32)` → `Dense(1)` | 1,345 |
| LSTM | `LSTM(64)` → `Dropout(0.2)` → `Dense(1)` | 18,753 |

**Training setup:** Adam optimizer (learning rate 0.001), MSE loss, batch size 256, up to 20 epochs, EarlyStopping on validation loss (patience 3, restore best weights). Both models trained for the full 20 epochs because validation loss kept improving.

### Results on the test set (Mar–Dec 2016, unseen data)

| Model | MAE (°C) | RMSE (°C) | MAE improvement vs baseline |
|---|---|---|---|
| Naive baseline | 0.738 | 1.031 | – |
| SimpleRNN | 0.491 | 0.693 | 33.5% |
| **LSTM** | **0.455** | **0.658** | **38.3%** |

### Learning curves

![Learning curves](images/learning_curves.png)

Training and validation loss drop sharply in the first epochs and then decrease steadily, with no upward turn in validation loss, so **neither model overfits**. The LSTM's validation loss is lower than its training loss because dropout is active only during training.

### Predictions vs actual values

![7-day prediction](images/prediction_7days.png)

Over the first 7 days of the test period, both models follow the actual temperature curve closely, including daily peaks and lows.

![LSTM scatter](images/lstm_scatter.png)

Across the whole test set, LSTM predictions sit tightly along the ideal `y = x` line across the full range of test temperatures (below −10 °C to above 30 °C), so the model is accurate in both cold and hot conditions.

### Discussion

1. **Both recurrent models clearly beat the naive baseline.** The naive baseline is already strong for a 1-hour horizon, because temperature changes slowly. Improvements of 33–38% show that the models learn real temporal patterns (daily cycle, trends, the effect of humidity and pressure) instead of simply copying the last value.
2. **LSTM is the most accurate model**, with an average error of about **0.46 °C**. Its gates let it use information from across the full 24-hour window more effectively than SimpleRNN.
3. **Trade-off:** the LSTM has about 14× more parameters and trained about 1.7× slower on CPU (~17 s vs ~10 s per epoch). For this short horizon, SimpleRNN is already a strong, lightweight option. The LSTM's advantage is expected to grow with longer windows or multi-step forecasts.
4. **Real-world usage:** using the last 24 hours of the dataset (ending 31 Dec 2016, 23:10), the LSTM forecast **−4.51 °C** for the next hour, which matches the cooling trend in the final hours of that day.

### Limitations and future work
- Only a 1-hour horizon was tested. A natural next step is multi-step forecasting (e.g., the next 24 hours).
- Longer input windows (e.g., 72 hours), stacked LSTM, GRU, or bidirectional layers could improve accuracy.
- Hyperparameters (units, learning rate, window size) were not tuned.
- The same pipeline could be applied to tropical weather data, such as observations from Indonesia's BMKG.

## 5. Coding

The full implementation is in [`LSTM_Temperature_Forecasting.ipynb`](LSTM_Temperature_Forecasting.ipynb) (with outputs). It can be run end-to-end in Google Colab with **Runtime → Run all**; the dataset is downloaded automatically.

### Repository structure
```
├── README.md                             # Project documentation
├── LSTM_Temperature_Forecasting.ipynb    # Full code with outputs (Google Colab)
├── requirements.txt                      # Python dependencies
└── images/                               # Figures used in this README
```

### Notebook workflow

| Step | Description |
|---|---|
| 1 | Import libraries and download the dataset |
| 2 | Load, resample to hourly, clean invalid values |
| 3 | Exploratory data analysis (statistics and plots) |
| 4 | Feature engineering, chronological split, normalization, windowing |
| 5 | Naive baseline evaluation |
| 6a / 6b | Build and train SimpleRNN and LSTM |
| 7 | Plot learning curves |
| 8 | Evaluate on the test set (MAE, RMSE in °C) |
| 9 | Visualize predictions vs actual values |
| 10 | Forecast the next hour from the latest 24 hours |

### Key code snippets

**Download and prepare data**
```python
!wget -q -nc https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip
!unzip -o -q jena_climate_2009_2016.csv.zip

raw = pd.read_csv("jena_climate_2009_2016.csv")
df = raw[5::6].copy()                                   # hourly
df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
df = df.set_index("Date Time")
df.loc[df["wv (m/s)"] < 0, "wv (m/s)"] = 0              # fix -9999 errors
```

**Cyclical time features, split, and normalization**
```python
ts = df.index.map(pd.Timestamp.timestamp).values
day, year = 24 * 60 * 60, 365.2425 * 24 * 60 * 60
df["day_sin"],  df["day_cos"]  = np.sin(ts * 2 * np.pi / day),  np.cos(ts * 2 * np.pi / day)
df["year_sin"], df["year_cos"] = np.sin(ts * 2 * np.pi / year), np.cos(ts * 2 * np.pi / year)

features = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)",
            "day_sin", "day_cos", "year_sin", "year_cos"]
data = df[features].values.astype("float32")

n = len(data); train_end = int(n * 0.7); val_end = int(n * 0.9)
mean, std = data[:train_end].mean(axis=0), data[:train_end].std(axis=0)
data_n = (data - mean) / std
target = data_n[:, 0]
```

**Sliding windows (24 hours → next hour)**
```python
WINDOW, BATCH = 24, 256
train_ds = keras.utils.timeseries_dataset_from_array(
    data_n[:train_end - WINDOW], target[WINDOW:train_end],
    sequence_length=WINDOW, batch_size=BATCH, shuffle=True, seed=42)
# val_ds and test_ds are built the same way on their own periods (shuffle=False)
```

**SimpleRNN model**
```python
rnn = keras.Sequential([
    layers.Input(shape=(WINDOW, len(features))),
    layers.SimpleRNN(32),
    layers.Dense(1)], name="SimpleRNN")
rnn.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
```

**LSTM model**
```python
lstm = keras.Sequential([
    layers.Input(shape=(WINDOW, len(features))),
    layers.LSTM(64),
    layers.Dropout(0.2),
    layers.Dense(1)], name="LSTM")
lstm.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])

es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
hist_lstm = lstm.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=[es])
```

**Evaluation in °C**
```python
pred_lstm = lstm.predict(test_ds).ravel() * std[0] + mean[0]
mae  = np.mean(np.abs(y_true - pred_lstm))
rmse = np.sqrt(np.mean((y_true - pred_lstm) ** 2))
```

### How to run
1. Click the **Open in Colab** badge at the top of this page.
2. (Optional) Select **Runtime → Change runtime type → T4 GPU** for faster training.
3. Select **Runtime → Run all**. The full run takes about 6–8 minutes on CPU.

To run locally:
```bash
pip install -r requirements.txt
jupyter notebook LSTM_Temperature_Forecasting.ipynb
```
(The `!wget`/`!unzip` lines need a Unix-like shell; on Windows, download and extract the ZIP manually.)

---

## References
- Max Planck Institute for Biogeochemistry, *Weather Station Jena*: https://www.bgc-jena.mpg.de/wetter/
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation, 9*(8), 1735–1780.
- TensorFlow tutorial, *Time series forecasting*: https://www.tensorflow.org/tutorials/structured_data/time_series
- Chollet, F. (2021). *Deep Learning with Python* (2nd ed.), Chapter 10. Manning.
