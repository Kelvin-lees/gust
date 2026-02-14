
import torch
import numpy as np

class MockDataManager:
    def __init__(self, num_tasks=10, num_points_per_task=100, spatial_range=(0, 10)):
        self.num_tasks = num_tasks
        self.num_points_per_task = num_points_per_task
        self.spatial_range = spatial_range

    def get_task_batch(self, batch_size=5):
        tasks = []
        for _ in range(batch_size):
            # Generate random spatial locations (x, y, z)
            # z is elevation
            x = torch.rand(self.num_points_per_task, 1) * self.spatial_range[1]
            y = torch.rand(self.num_points_per_task, 1) * self.spatial_range[1]
            z = torch.rand(self.num_points_per_task, 1) * 1000 # Elevation 0-1000m
            
            # Generate mock NWP data (correlated with truth but biased)
            nwp_wind = torch.rand(self.num_points_per_task, 1) * 20 # 0-20 m/s
            
            # Generate mock DEM derivatives (slope, aspect)
            slope = torch.rand(self.num_points_per_task, 1) * 45 # 0-45 degrees
            
            # Generate mock Time features (sin/cos of hour)
            hour = torch.randint(0, 24, (1,)).item()
            time_sin = torch.sin(torch.tensor(hour * 2 * np.pi / 24)).repeat(self.num_points_per_task, 1)
            time_cos = torch.cos(torch.tensor(hour * 2 * np.pi / 24)).repeat(self.num_points_per_task, 1)

            # Features: [x, y, z, nwp, slope, time_sin, time_cos]
            # Note: In real app, x,y are used for kernel, others for mean/kernel as needed.
            # Here we stack them all for simplicity, the model will slice.
            features = torch.cat([x, y, z, nwp_wind, slope, time_sin, time_cos], dim=1)
            
            # True wind gust (synthetic target)
            # biased NWP + some spatial functions + noise
            true_wind = nwp_wind * 0.8 + 2.0 * torch.sin(x * 0.5) + torch.cos(y * 0.5) + torch.randn(self.num_points_per_task, 1) * 0.5
            
            tasks.append((features, true_wind))
            
        return tasks

if __name__ == "__main__":
    dm = MockDataManager()
    batch = dm.get_task_batch(2)
    print(f"Generated {len(batch)} tasks")
    print(f"Task 0 features shape: {batch[0][0].shape}")
    print(f"Task 0 targets shape: {batch[0][1].shape}")
