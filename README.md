# SUNSHIELD: A Deep Learning-Based Framework for Fault Detection in PV Systems

Solar energy is growing fast, and large photovoltaic (PV) plants need continuous monitoring to stay reliable.
Their power, irradiance and temperature change all the time with the weather, so it is hard to tell a normal
change from a real problem. Many plants still rely on reactive or time-based maintenance, which can miss a
fault until the power loss is already large.

**SUNSHIELD** detects **power-loss faults** in solar plant data and gives an early warning. A deep learning model
learns how much AC power each inverter **should** produce from the weather. When the actual power is clearly
**below** that expectation, the reading is flagged as a fault.

Three time-series models are built and compared in the same framework, on the same data and with the same
detection rule: **LSTM, BiLSTM and GRU**. All three reach a test F1 of about **0.98** against the rule-based
reference labels, compared with **0.36** for a naive baseline.

*Graduation project, Computer Science Department, King Saud University. The project supports the renewable
energy goals of Saudi Vision 2030.*

---

## Scope

- **Detection, not diagnosis.** Every daylight reading gets a binary decision (1 = fault, 0 = normal). The system
  does not find the cause of the fault; that is left to field experts.
- **Fault = power loss.** A fault is an AC power reading that is clearly below what the measured weather allows.
- **Software only.** The study uses a public dataset; hardware and real-time deployment are outside the scope.
- **Decision support.** SUNSHIELD only raises alerts; it does not control the plant.

## Pipeline

The pipeline follows the five phases of the methodology.

```mermaid
flowchart TB
    A["<b>1. Data Acquisition</b><br/>Public Kaggle PV dataset<br/>2 plants, 44 inverters, 34 days, 15-min readings"]
    B["<b>2. Data Preprocessing</b><br/>Merge generation and weather data<br/>Remove night readings (irradiation = 0)<br/>Fill weather gaps ≤ 1 h, scale the inputs<br/>Split by whole days: 24 / 5 / 5 days"]
    L["<b>Rule-based reference labels</b><br/>Expected power E = β·G<br/>Fault = 1 if (A − E)/E #lt; median − 3·MAD<br/>(G #gt; 0.1, per inverter)"]
    C["<b>3. Model Training</b><br/>LSTM / BiLSTM / GRU<br/>Inputs: irradiation, ambient and module<br/>temperature over a window of W readings<br/>Target: AC power; normal readings only"]
    D["<b>4. Fault Detection</b><br/>Residual r = (A − P) / max(P, 1 kW)"]
    Q{"r #lt; median − k·MAD<br/>of the training<br/>residuals?"}
    F["Fault (1)"]
    N["Normal (0)"]
    E["<b>5. Evaluation</b><br/>Forecasting: MSE, RMSE, MAE<br/>Detection against the labels:<br/>precision, recall, F1-score"]

    A --> B
    B --> L
    B --> C
    L --> C
    C --> D
    D --> Q
    Q -- yes --> F
    Q -- no --> N
    F --> E
    N --> E
    L -. reference labels .-> E

    classDef step fill:#eaf1fb,stroke:#2f5597,color:#1b2a41
    classDef labels fill:#fdf2e0,stroke:#d08b2c,color:#1b2a41
    classDef fault fill:#fde8e8,stroke:#c0392b,color:#1b2a41
    classDef normal fill:#e7f5ea,stroke:#3c8d4f,color:#1b2a41
    class A,B,C,D,E,Q step
    class L labels
    class F fault
    class N normal
```

1. **Data Acquisition.** Public Kaggle data from two solar plants in India: 22 inverters per plant, one reading
   every 15 minutes for 34 days. Each plant has a generation file and a weather file.
2. **Data Preprocessing.** The generation and weather files are merged on the time stamp. Night readings are
   removed by irradiation (not by clock time), weather gaps of one hour or less are filled, and the inputs are
   standardized on the training days. The days are split in time order: 24 training, 5 validation and 5 test
   days, so neighbouring readings never fall in different sets.
3. **Model Training.** Each model predicts the AC power at time *t* from the weather of the last *W* readings
   (irradiation, ambient temperature and module temperature). Past power is not an input, so a fault cannot leak
   into the prediction. The models are trained on normal readings only (MSE loss, Adam, early stopping).
4. **Fault Detection.** The relative residual `r = (A − P) / max(P, 1 kW)` compares the actual power *A* with the
   prediction *P*. A reading is a fault when `r < median(r) − k · 1.4826 · MAD(r)`, where the median and the MAD
   come from the training residuals of the same inverter. Only the lower side is used, because the scope is power
   below the expected. The value of *k* is chosen on the training data (best F1).
5. **Evaluation.** Forecasting error (MSE, RMSE, MAE) and detection quality (precision, recall, F1).

**Why rule-based labels?** The dataset has no fault log. A simple rule gives every daylight reading a reference
label: the power expected from the irradiation is `E = β · G` (β = median ratio of power to irradiation of the
inverter), and a reading is labelled a fault when `(A − E) / E` is far below its usual value. The labels select the
normal training readings and are used to evaluate the detection. They mean "far below what the irradiation
allows", not a confirmed fault.

## The three models

| Model | Layers | Window | Parameters | Best k |
| --- | --- | --- | --- | --- |
| LSTM | LSTM(64) → LSTM(32) → Dense(1) | 48 readings (12 h) | 29,857 | 5 |
| BiLSTM | Bidirectional LSTM(64) → Bidirectional LSTM(32) → Dense(1) | 8 readings (2 h) | 76,097 | 5 |
| GRU | GRU(64) → GRU(32) → Dense(1) | 64 readings (16 h) | 22,689 | 4.5 |

The window of each model was chosen by its lowest validation loss; *k* was chosen on the training data.

## Results (test days)

| Model | RMSE on normal readings | MAE on normal readings | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| LSTM | 48.4 kW | 32.7 kW | 0.981 | 0.976 | 0.978 |
| BiLSTM | 50.3 kW | 34.3 kW | 0.977 | 0.981 | 0.979 |
| GRU | 48.6 kW | 32.6 kW | 0.973 | 0.986 | 0.980 |
| Naive baseline (last actual value) | 177.6 kW | — | 0.447 | 0.300 | 0.358 |

The three models are very close: the difference is a few readings out of 738 labelled faults, so no model is
clearly better. Full table: [`results/model_comparison.csv`](results/model_comparison.csv).

## Testing with injected faults (E6)

The labels and the detection both use the irradiation sensor, so a high F1 can partly come from this shared
basis. As an independent check, faults are **injected** at known positions into the measured AC power of the test
days (2 % of the scored readings, only on normal readings, 10 random seeds). The detector of each model is not
changed, and no model is retrained: the models use only the weather, so the injection changes the actual power but
not the prediction. The sources of every fault type are listed in the E6 notebook.

| Fault group | What is injected | Main result |
| --- | --- | --- |
| Benchmark faults | Dropout, scaling, spike, stuck sensor, noise (1–6 readings) | F1 0.623 (LSTM), 0.626 (BiLSTM), 0.643 (GRU) |
| Physical PV faults | String disconnection, recurring shading, soiling, dust after a storm, thermal derating, inverter trips | Inverter trips found in 97–98 % of their readings; the others in 0–24 % |
| Faults of known size | Constant drop of 5–50 % and 100 % for 2 hours | Half of the readings found from a drop of about 29 % (LSTM), 27 % (BiLSTM), 26 % (GRU) |

Precision, recall and F1 on the benchmark faults (test days, mean ± std of 10 seeds):

| Model | Precision | Recall | F1 |
| --- | --- | --- | --- |
| LSTM | 0.866 ± 0.020 | 0.491 ± 0.092 | 0.623 ± 0.076 |
| BiLSTM | 0.845 ± 0.022 | 0.502 ± 0.093 | 0.626 ± 0.076 |
| GRU | 0.831 ± 0.024 | 0.528 ± 0.090 | 0.643 ± 0.072 |

![Recall for each size of the injected drop](results/fault_injection/plots/Figure19_recall_vs_drop_size.png)

*Recall on injected faults for each drop size (test days, mean ± std of 10 seeds). The dashed line marks 50 % of
the injected readings found.*

Every injected reading of seed 42 (test days), with its original power, its value after injection, the prediction of
the model and whether the model detected it, is in one Excel file per model:
[`E6_injected_readings_LSTM.xlsx`](results/fault_injection/E6_injected_readings_LSTM.xlsx),
[`E6_injected_readings_BiLSTM.xlsx`](results/fault_injection/E6_injected_readings_BiLSTM.xlsx),
[`E6_injected_readings_GRU.xlsx`](results/fault_injection/E6_injected_readings_GRU.xlsx).

## Limitations

- The dataset has no fault log, so the rule-based labels show that the power is far below what the irradiation
  allows, but they do not confirm the cause.
- The detector finds large and sudden losses well, but small persistent losses (below about 26–29 %), such as
  string disconnection, shading and soiling, are mostly missed. Readings above the expected power are never
  flagged, because the limit is one-sided.
- Only 34 days of data are available, so seasonal changes are not covered.

Future work: evaluation on confirmed fault logs, a two-sided limit, a method for small persistent shifts (such as
CUSUM), and at least one year of data.

## Repository structure

```
SUNSHIELD/
├── notebooks/
│   ├── 1_data_preprocessing.ipynb        shared by the three models
│   ├── 2_ground_truth.ipynb              rule-based labels, shared by the three models
│   ├── LSTM/     3_lstm_training · 4_lstm_detection · 5_lstm_plots_final_files
│   ├── BiLSTM/   3_bilstm_training · 4_bilstm_detection · 5_bilstm_plots_final_files
│   ├── GRU/      3_gru_training · 4_gru_detection · 5_gru_plots_final_files
│   ├── experiments/      E4_per_plant_model · E5_single_feature
│   └── fault_injection/  E6_fault_injection_3_models
├── models/        lstm_model.keras · bilstm_model.keras · gru_model.keras
└── results/
    ├── model_comparison.csv
    └── fault_injection/   tables (CSV, Excel), plots, and the injected readings of every model (Excel)
```

## How to run (Google Colab)

Run the notebooks in order. Each one asks you to upload the files it needs and gives you a zip for the next one.

| Step | Notebook | Upload | You get |
| --- | --- | --- | --- |
| 1 | `1_data_preprocessing` | the 4 Kaggle CSV files | `step1_outputs.zip` |
| 2 | `2_ground_truth` (rule-based labels) | `step1_outputs.zip` | `step2_outputs.zip` |
| 3 | `3_<model>_training` (GPU recommended) | `step1_outputs.zip`, `step2_outputs.zip` | `step3_outputs.zip` |
| 4 | `4_<model>_detection` | `step2_outputs.zip`, `step3_outputs.zip` | `step4_outputs.zip` |
| 5 | `5_<model>_plots_final_files` | `step1`, `step2`, `step4` zips | `final_outputs.zip` |
| E6 | `E6_fault_injection_3_models` | the `step4_outputs.zip` of each model, renamed `step4_LSTM.zip`, `step4_BiLSTM.zip`, `step4_GRU.zip` | `E6_injection_3_models.zip` |

Steps 1 and 2 are the same for all models. Steps 3–5 are run once per model, from that model's folder.

## Data

[Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) on Kaggle: two
plants in India, 22 inverters each, readings every 15 minutes for 34 days (15 May – 17 June 2020). Files:
`Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`,
`Plant_2_Weather_Sensor_Data.csv`. The data is not stored in this repository; download it from Kaggle.
