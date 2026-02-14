
import torch
import gpytorch
import numpy as np
from data_utils import MockDataManager
from model import HybridGPModel

def train(num_epochs=5, num_tasks_per_epoch=10, batch_size=5):
    # Data Manager
    dm = MockDataManager()
    
    # Feature dimensions
    # Features: [x, y, z, nwp, slope, time_sin, time_cos]
    # Indices:   0, 1, 2, 3,   4,     5,        6
    feature_dims = {
        'mean': [3, 4, 5, 6], # NWP + Slope + Time (for Mean NN)
        'kernel': [0, 1, 2, 4] # Spatial + Slope (for Kernel NN)
    }

    # Initialize model with dummy data to set shapes
    dummy_x = torch.zeros(1, 7)
    dummy_y = torch.zeros(1)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = HybridGPModel(dummy_x, dummy_y, likelihood, feature_dims)
    
    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
    ], lr=0.01)
    
    # Training Loop (Algorithm 1)
    model.train()
    likelihood.train()
    
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for _ in range(num_tasks_per_epoch):
            # Sample batch of tasks D_i ~ D
            tasks = dm.get_task_batch(batch_size)
            
            task_losses = []
            for features, targets in tasks:
                # We need to set train data for each task
                model.set_train_data(features, targets.squeeze(), strict=False)
                
                output = model(features)
                loss = -mll(output, targets.squeeze())
                task_losses.append(loss)
            
            # Compute average loss for the batch
            batch_loss = torch.stack(task_losses).mean()
            
            # Backprop
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            
            epoch_loss += batch_loss.item()
            
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss/num_tasks_per_epoch:.4f}")

    # Save model
    torch.save(model.state_dict(), "model_state.pth")
    torch.save(likelihood.state_dict(), "likelihood_state.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train()
