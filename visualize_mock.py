
import torch
import gpytorch
import matplotlib.pyplot as plt
import numpy as np
from data_utils import MockDataManager
from model import HybridGPModel

def visualize_results(model_path="model_state.pth", likelihood_path="likelihood_state.pth"):
    # Feature dimensions
    feature_dims = {
        'mean': [3, 4, 5, 6],
        'kernel': [0, 1, 2, 4]
    }

    # Load Model
    dummy_x = torch.zeros(1, 7)
    dummy_y = torch.zeros(1)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = HybridGPModel(dummy_x, dummy_y, likelihood, feature_dims)
    
    try:
        model.load_state_dict(torch.load(model_path))
        likelihood.load_state_dict(torch.load(likelihood_path))
    except FileNotFoundError:
        print("Model file not found. Please train first.")
        return

    model.eval()
    likelihood.eval()

    # Get a test task
    dm = MockDataManager(num_points_per_task=100)
    tasks = dm.get_task_batch(1)
    test_features, test_targets = tasks[0]
    
    # Split Context / Target
    n_context = 50
    train_x = test_features[:n_context]
    train_y = test_targets[:n_context].squeeze()
    test_x = test_features[n_context:]
    test_y_true = test_targets[n_context:].squeeze()

    # Predict
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        model.set_train_data(train_x, train_y, strict=False)
        observed_pred = likelihood(model(test_x))
        mean = observed_pred.mean
        lower, upper = observed_pred.confidence_region()
    
    # Plot
    plt.figure(figsize=(10, 5))
    
    # Plot True vs Predicted
    plt.plot(test_y_true.numpy(), 'k*', label='True Wind Gust')
    plt.plot(mean.numpy(), 'b', label='Predicted Mean')
    plt.fill_between(range(len(test_y_true)), lower.numpy(), upper.numpy(), alpha=0.3, label='Confidence')
    
    plt.legend()
    plt.title("Mock Data Wind Gust Prediction (Hybrid GP)")
    plt.xlabel("Sample Index")
    plt.ylabel("Wind Speed (m/s)")
    
    output_file = "prediction_plot.png"
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    visualize_results()
