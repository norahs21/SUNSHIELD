# SUNSHIELD: fault detection for solar inverters with deep learning

SUNSHIELD finds faults in solar power plants. A deep learning model learns how much power each inverter **should**
produce from the weather. When an inverter produces clearly **less** than expected, SUNSHIELD raises an alarm.

We built and compared three models, **LSTM, BiLSTM and GRU**, on the same data and with the same detection rule.
All three find the labelled faults with a test F1 of about **0.98**.

*CSC 497 Graduation Project, King Saud University.*

---

## How it works (in simple words)

1. **Learn normal behaviour.** The model sees only the weather (irradiation, ambient temperature, module temperature)
   and predicts the AC power of the inverter. It is trained on normal readings only, so it learns what a healthy
   inverter produces.
2. **Compare.** For every reading we compare the actual power **A** with the predicted power **P**:
   `r = (A − P) / max(P, 1 kW)`.
3. **Decide.** A reading is a fault when its residual is much lower than usual for that inverter:
   `r < median(r) − k × 1.4826 × MAD(r)`, where the median and the MAD come from the training readings of the
   inverter. The value of k is chosen on the training data (best F1).

```mermaid
flowchart LR
    A["Kaggle data<br/>2 plants, 44 inverters,<br/>15-min readings"] --> B["1 · Preprocessing"]
    B --> C["2 · Ground truth<br/>(rule-based labels)"]
    C --> D["3 · Train the model<br/>LSTM / BiLSTM / GRU"]
    D --> E["4 · Detection<br/>residual + limit"]
    E --> F["5 · Plots and<br/>final files"]
    E --> G["E6 · Fault injection<br/>(test with known faults)"]
```

## The three models

| Model | Layers | Window | Parameters |
| --- | --- | --- | --- |
| LSTM | LSTM(64) → LSTM(32) → Dense(1) | 48 readings (12 h) | 29,857 |
| BiLSTM | Bidirectional LSTM(64) → Bidirectional LSTM(32) → Dense(1) | 8 readings (2 h) | 76,097 |
| GRU | GRU(64) → GRU(32) → Dense(1) | 64 readings (16 h) | 22,689 |

The window of each model was chosen by its lowest validation loss (Notebook 3). Inputs: 3 weather features.

## Results (test days)

| Model | RMSE on normal readings | MAE on normal readings | k | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| LSTM | 48.4 kW | 32.7 kW | 5.0 | 0.981 | 0.976 | 0.978 |
| BiLSTM | 50.3 kW | 34.3 kW | 5.0 | 0.977 | 0.981 | 0.979 |
| GRU | 48.6 kW | 32.6 kW | 4.5 | 0.973 | 0.986 | 0.980 |

The three models are very close. Full table: [`results/model_comparison.csv`](results/model_comparison.csv).

## Testing with injected faults (E6)

The F1 above compares the detector with rule-based labels. To test it on faults whose position we know exactly, we
**injected** faults into the measured power of the test days (2 % of the readings, 10 random seeds) and checked
which ones each model found. The models are not retrained: they use only the weather, so the injection changes the
actual power but not the prediction.

- **Benchmark faults** (dropout, scaling, spike, stuck sensor, noise) from Bradl et al. (2026):
  F1 = 0.623 (LSTM), 0.626 (BiLSTM), 0.643 (GRU).
- **Physical PV faults** from the literature: inverter trips are found (97–98 %), but string disconnection, shading,
  dust and soiling are mostly missed (0–24 %).
- **Faults of known size:** half of the injected readings are found from a drop of about **29 % (LSTM),
  27 % (BiLSTM) and 26 % (GRU)**.

![Recall vs drop size](results/fault_injection/plots/Figure19_recall_vs_drop_size.png)

**Limitation.** The detector finds large drops well, but small persistent losses (below about 26–29 %) and readings
that are too high are not detected. A two-sided limit and a method for small persistent shifts (such as CUSUM) are
future work.

## Repository structure

```
SUNSHIELD/
├── notebooks/
│   ├── 1_data_preprocessing.ipynb        shared by the three models
│   ├── 2_ground_truth.ipynb              shared by the three models
│   ├── LSTM/     3_lstm_training · 4_lstm_detection · 5_lstm_plots_final_files
│   ├── BiLSTM/   3_bilstm_training · 4_bilstm_detection · 5_bilstm_plots_final_files · optional_bilstm_tuning
│   ├── GRU/      3_gru_training · 4_gru_detection · 5_gru_plots_final_files
│   ├── experiments/      E4_per_plant_model · E5_single_feature
│   └── fault_injection/  E6_fault_injection_3_models
├── models/        lstm_model.keras · bilstm_model.keras · gru_model.keras
└── results/
    ├── model_comparison.csv
    └── fault_injection/   tables (CSV, Excel) and plots
```

## How to run (Google Colab)

Run the notebooks in order. Each one asks you to upload the files it needs and gives you a zip for the next one.

| Step | Notebook | Upload | You get |
| --- | --- | --- | --- |
| 1 | `1_data_preprocessing` | the 4 Kaggle CSV files | `step1_outputs.zip` |
| 2 | `2_ground_truth` | `step1_outputs.zip` | `step2_outputs.zip` |
| 3 | `3_<model>_training` (GPU recommended) | `step1_outputs.zip`, `step2_outputs.zip` | `step3_outputs.zip` |
| 4 | `4_<model>_detection` | `step2_outputs.zip`, `step3_outputs.zip` | `step4_outputs.zip` |
| 5 | `5_<model>_plots_final_files` | `step1`, `step2`, `step4` zips | `final_outputs.zip` |
| E6 | `E6_fault_injection_3_models` | the `step4_outputs.zip` of each model, renamed `step4_LSTM.zip`, `step4_BiLSTM.zip`, `step4_GRU.zip` | `E6_injection_3_models.zip` |

Steps 1 and 2 are the same for all models. Steps 3–5 are run once per model, from that model's folder.

## Data

[Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) on Kaggle: two
plants in India, 22 inverters each, readings every 15 minutes for 34 days (May–June 2020). Files:
`Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`,
`Plant_2_Weather_Sensor_Data.csv`. The data is not stored in this repository; download it from Kaggle.

Days are split in time order: 70 % training, 15 % validation, 15 % testing.

## References

- Bradl, H., Hofer-Schmitz, K., Grippa, P., Hofer, G. (2026). *Benchmarking Time-Series Anomaly Detection Algorithms
  for Photovoltaic Plants.* European Conference of the PHM Society. (fault injection method)
- Leys, C. et al. (2013). *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation
  around the median.* Journal of Experimental Social Psychology 49(4). (median and MAD)
- The sources of the physical faults (R1–R11) are listed in the E6 notebook and in
  `results/fault_injection/E6_injection_results.xlsx` (sheet *References*).
