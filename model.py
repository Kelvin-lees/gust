
import torch
import gpytorch

class NeuralMean(gpytorch.means.Mean):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

class DeepKernel(torch.nn.Module):
    def __init__(self, input_dim, output_dim=2, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)

class HybridGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, feature_dims):
        """
        feature_dims: dict specifying which columns of x correspond to which feature sets
        e.g., {'mean': [3, 4, 5, 6], 'kernel': [0, 1, 2, 4]} 
        """
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = NeuralMean(input_dim=len(feature_dims['mean']))
        
        # Deep Kernel: NN projection -> RBF Kernel
        # The paper uses RFF, but gpytorch's RFFKernel is compatible with ExactGP logic
        # For now, we use RBFKernel on transformed inputs (Deep Kernel Learning)
        # If RFF is strictly required for scalability, we can swap RBFKernel with RFFKernel
        self.feature_extractor = DeepKernel(input_dim=len(feature_dims['kernel']))
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=2) # output_dim of DeepKernel is 2
        )
        
        self.feature_dims = feature_dims

    def forward(self, x):
        # Slice inputs for mean and kernel
        mean_input = x[:, self.feature_dims['mean']]
        kernel_input = x[:, self.feature_dims['kernel']]
        
        mean_x = self.mean_module(mean_input)
        
        projected_x = self.feature_extractor(kernel_input)
        covar_x = self.covar_module(projected_x)
        
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

if __name__ == "__main__":
    # Test
    # Features: [x, y, z, nwp, slope, time_sin, time_cos]
    # Indices:   0, 1, 2, 3,   4,     5,        6
    feature_dims = {
        'mean': [3, 4, 5, 6], # NWP + Slope + Time
        'kernel': [0, 1, 2, 4] # Spatial + Slope
    }
    
    train_x = torch.randn(10, 7)
    train_y = torch.randn(10)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = HybridGPModel(train_x, train_y, likelihood, feature_dims)
    
    model.eval()
    likelihood.eval()
    with torch.no_grad():
        output = model(train_x)
        print("Mean shape:", output.mean.shape)
