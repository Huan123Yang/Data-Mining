import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

def anomaly_detect(data, W, q):
    # step size = 1
    L = len(data)
    predict = np.zeros(L, dtype=int)
    for R in range(L - W):
        window = data[R : R + W]
        point_to_label_index = R + W
        T_i = np.percentile(window[~np.isnan(window)], q, method="linear")
        if data[point_to_label_index] >= T_i:
            predict[point_to_label_index] = 1 # Anomaly
        else:
            predict[point_to_label_index] = 0 # Normal
    return predict

file_path = "AG_NO3_fill_cells_remove_NAN-2.csv"
f = pd.read_csv(file_path)
f['Date'] = pd.to_datetime(f['Date'])
data = f['NO3N'].values
ground_truth = f['Student_Flag'].values
W = 500 # Window Size
q = 99.0 # Percentile
predictions = anomaly_detect(data, W, q)
TP = np.sum((predictions == 1) & (ground_truth == 1))
FP = np.sum((predictions == 1) & (ground_truth == 0))
FN = np.sum((predictions == 0) & (ground_truth == 1))
TN = np.sum((predictions == 0) & (ground_truth == 0))
P_data = TP + FN 
N_data = TN + FP 
P_report = 77
N_report = 30790 - P_report
normal_accuracy_report = TN / N_report
anomaly_accuracy_report = TP / P_report
print(f"--- Results (W={W}, q={q}) ---")
print(f"TP (True Positive): {TP}")
print(f"FP (False Positive): {FP}")
print(f"FN (False Negative): {FN}")
print(f"TN (True Negative): {TN}")
print(f"Total Actual Anomalies (P) in data: {P_data}")
print(f"Total Actual Normals (N) in data: {N_data}")
print(f"Normal Event Detection Accuracy (TN/N_report): {normal_accuracy_report:.4f}")
print(f"Anomaly Event Detection Accuracy (TP/P_report): {anomaly_accuracy_report:.4f}")
f['Predicted_Anomaly'] = predictions
f['Ground_Truth'] = ground_truth
f['Anomaly_GT_Value'] = f.apply(lambda row: row['NO3N'] if row['Ground_Truth'] == 1 else np.nan, axis=1)
f['Anomaly_Predicted_Value'] = f.apply(lambda row: row['NO3N'] if row['Predicted_Anomaly'] == 1 else np.nan, axis=1)
plt.figure(figsize=(15, 6))
plt.plot(f['Date'], f['NO3N'], label='NO3N', color='gray', linewidth=0.5)
plt.scatter(f['Date'], f['Anomaly_GT_Value'], marker='o', color='green', s=20, label='Ground Truth Anomaly')
plt.scatter(f['Date'], f['Anomaly_Predicted_Value'], marker='x', color='red', s=40, label='Predicted Anomaly')
plt.title(f'NO3N Time Series with Detected Anomalies (W={W}, q={q})')
plt.xlabel('Date')
plt.ylabel('NO3N Concentration')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('anomaly_detection_plot_final.png')