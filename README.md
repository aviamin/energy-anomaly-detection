# Energy Anomaly Detection

My submission to the Presidential AI Challenge: an LSTM that learns a home's normal energy use, so that readings far from its forecast can be flagged as possible problems, such as failing HVAC, a stuck heater, or something left on.

## How it works

Each building's electricity use is recorded twice a day, split by end use (lighting, heating, cooling, water heating, appliances), along with temperature, humidity, and building information such as floor area and number of occupants.

```
last 7 days (14 half-day readings × 15 features)
        │
        v
TimeDistributed Dense(128) → Dropout(0.2) → LSTM(64) → Dense(32) → Dense(1)
        │
        v
forecast of total energy for the next half-day
        │
        v
large gap between forecast and actual reading → possible anomaly
```

**Features:** total and per-end-use energy, temperature, humidity, cyclical encodings of month and time of day, occupants, square footage, and a rolling mean and standard deviation of total use.

## Training

- About 142,000 sequences from roughly 200 buildings over one year (2018)
- The last 25% of sequences, which are buildings the model never trained on, are held out for validation
- Adam optimizer, MSE loss on min-max-scaled targets, 50 epochs, batch size 128

Final validation MSE is about 6.9 × 10⁻⁴ on the scaled target (RMSE ≈ 2.6% of the range), close to the training loss, so the model generalizes to buildings it hasn't seen.

| Earlier version | Final model |
|---|---|
| ![Earlier model loss](model1.png) | ![Final model loss](model3.png) |

## Files

- `training.ipynb`: data loading, sequence building, model, and training
- `model3.keras`: trained final model
- `example_data.csv`: one building's normalized data, showing the input format

## Built with

Python · TensorFlow / Keras · pandas · NumPy · scikit-learn · matplotlib
