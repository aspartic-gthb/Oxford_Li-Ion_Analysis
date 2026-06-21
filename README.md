# Li-Ion Battery Diagnostics: Capacity & RUL Prediction
## (Oxford Battery Degradation Dataset Analysis)

Welcome! This repository contains an interactive machine learning workflow to analyze and forecast battery aging. Using constant-current discharge profiles from the **Oxford Battery Degradation Dataset**, we estimate:
1. **State of Health (SOH)**: Predicting the battery's current capacity ($Ah$) from real-time operational signatures.
2. **Remaining Useful Life (RUL)**: Estimating how many cycles are left before the battery degrades past its retirement threshold.

Our goal is to demonstrate how raw operational signals (voltage, temperature, and time) can be turned into predictive diagnostics that are lightweight enough to run directly on low-power **Edge Computing Hardware** (like microcontrollers in electric vehicles or grid storage).

---

## 📖 The Core Narrative: Why Battery ML?

Traditionally, to find out how much capacity a battery has left, you have to perform a **full discharge test**—draining the battery completely in a controlled lab environment. For an electric vehicle or a smartphone, this is highly impractical.

Instead, we use **Machine Learning** to look at the first few seconds of a discharge event and its thermal signature. By monitoring how internal resistance grows and how the battery heats up, we can estimate its capacity and remaining life instantly.

### 🔋 The Physics of Aging
As lithium-ion pouch cells cycle:
- **SEI Layer Growth**: The Solid Electrolyte Interphase (SEI) layer grows on the anode, consuming active lithium and restricting lithium-ion flow. This is observed physically as a rise in **Internal Resistance ($R_{est}$)**.
- **Joule Heating ($I^2R$)**: Because internal resistance increases, the battery dissipates more power as heat during discharge. This shows up as a higher **Temperature Rise ($T_{rise}$)**.
- **Capacity Fade**: The combination of active lithium loss and impedance rise leads to a gradual decline in the discharge capacity ($Ah$).

---

## 🗂️ Dataset Overview

The analysis uses data from **8 Kokam lithium-ion pouch cells** (nominal capacity: $740\text{ mAh}$ / $0.74\text{ Ah}$) cycled under accelerated aging conditions:
- **Ambient Chamber Temp**: Constant $40\text{ }^\circ\text{C}$ to speed up degradation.
- **Discharge Profile**: Alternated charging with an urban driving profile (Artemis drive cycle).
- **Cleaned Data**: Summarized cycle-by-cycle in [Oxford_Battery_Cleaned.csv](file:///c:/Users/aspartic/Desktop/Edge_Computing_Hardware/dataset_2_oxford_li_ion/Oxford_Battery_Cleaned.csv).

---

## 🛠️ Machine Learning Approach

We evaluate two regression approaches:
1. **Ridge Regression (Linear Baseline)**: A simple, regularized linear equation. It runs in $O(1)$ time, making it ideal for flashing directly onto edge microcontrollers.
2. **Gradient Boosting Regressor (Non-linear Ensemble)**: A decision tree ensemble that maps complex, non-linear degradation dynamics.

### Feature Configurations for RUL
We evaluate Remaining Useful Life (RUL) under two scenarios:
* **Full Features**: Uses cycle count and physical measurements. Perfect for systems that keep a continuous history log.
* **Physical Features Only**: Excludes cycle count. Essential for **second-life battery applications** (like reusing old EV batteries for solar grid storage) where historical usage logs are lost, and we must diagnose the battery purely from its physical state.

---

## 📊 Summary of Model Performance

Here is how the models compare when predicting the remaining cycles (RUL) up to the **$80\%$ EOL threshold ($0.592\text{ Ah}$)**:

| Scenario / Model | MAE (cycles) | RMSE (cycles) | R² Score |
| :--- | :---: | :---: | :---: |
| **Ridge Regression (Full Features)** | 681.2 | 863.6 | 0.7537 |
| **Gradient Boosting (Full Features)** | **361.8** | **524.3** | **0.9092** |
| **Ridge Regression (Physical Only)** | 1381.3 | 1669.7 | 0.0793 |
| **Gradient Boosting (Physical Only)** | **388.6** | **533.0** | **0.9062** |

### Key Takeaway: Cycle-Free Diagnostics Work!
Notice that the Gradient Boosting model's $R^2$ score drops by less than $0.3\%$ when cycle count is removed (from **$0.9092$ to $0.9062$**). This means **internal resistance ($R_{est}$) and temperature rise are excellent standalone indicators of battery age**, allowing accurate RUL estimations without cycle logs.

---

## 🚀 How to Run and Explore

All exploration, visual plots, and models are fully integrated into the pre-executed Jupyter Notebook:
- 💻 **Interactive Notebook**: [explore_and_model.ipynb](file:///c:/Users/aspartic/Desktop/Edge_Computing_Hardware/dataset_2_oxford_li_ion/explore_and_model.ipynb)

### Running the BMS Inference Simulation
At the very end of the notebook (Section 5.8), there is a simulated edge-estimation function `bms_estimate_rul`. You can test different operational readings to see what the models predict:

```python
# Simulated BMS Inputs
cycle_count = 3000
resistance_ohms = 0.0275  # 27.5 mOhms
temp_rise = 1.35          # 1.35 °C rise
mean_temp = 40.75         # 40.75 °C mean

# Run inference
pred_rul, model_type = bms_estimate_rul(cycle_count, resistance_ohms, temp_rise, mean_temp, use_physical_only=True)
print(f"[{model_type}] Predicted Remaining Life: {pred_rul:.1f} cycles")
```

---

## 📈 Visualizations Saved in `plots/`
The notebook generates and saves the following plots to the [plots/](file:///c:/Users/aspartic/Desktop/Edge_Computing_Hardware/dataset_2_oxford_li_ion/plots) folder:
* `capacity_degradation_temp.png`: Cell-by-cell capacity fade trajectories.
* `impedance_space_evolution.png`: 3D-like scatter plot showing how resistance and thermal profiles drift as capacity fades.
* `capacity_vs_cycle_eol.png`: Capacity degradation with horizontal EOL lines and cell-specific retirement markers.
* `rul_vs_cycle.png`: Remaining Useful Life countdown curves.
* `rul_actual_vs_predicted.png`: RUL scatter plot comparing actual vs. predicted values against the perfect diagonal reference.
