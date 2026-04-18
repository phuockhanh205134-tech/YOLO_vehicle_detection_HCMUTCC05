import os
import shutil

# Path where your training results are stored
results_dir = 'runs/detect/vehicle_model_v15'
output_dir = 'Report_Final_Assets'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# These files mimic the Roboflow "Performance" tab
assets = {
    'results.png': 'Training_Metrics_Summary.png',
    'confusion_matrix_normalized.png': 'Class_Confusion_Heatmap.png',
    'F1_curve.png': 'F1_Score_Efficiency.png',
    'val_batch0_pred.jpg': 'Model_Visual_Predictions.jpg'
}

for src, dest in assets.items():
    path = os.path.join(results_dir, src)
    if os.path.exists(path):
        shutil.copy(path, os.path.join(output_dir, dest))

print(f"Report assets exported to {output_dir} with clear names!")