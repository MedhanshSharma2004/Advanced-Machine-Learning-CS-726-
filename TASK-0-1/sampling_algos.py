import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torch.optim import Adam
from torch.nn import functional as F
from torch.nn import Module, Linear, ReLU
from get_results import EnergyRegressor, EnergyDataset, Tester
import time

# --- Settings ---
FEAT_DIM = 784
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# --- Algo1 Sampler Class ---
class Algo1_Sampler:
    def __init__(self, model, dataset, num_steps=1000, tau=1e-3, burn_in=100, batch_size=64):
        self.model = model.eval()
        self.dataset = dataset
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.num_steps = num_steps
        self.tau = tau
        self.burn_in = burn_in
        self.batch_size = batch_size
        self.device = next(model.parameters()).device

    def energy(self, x):
        return self.model(x)

    def grad_energy(self, x):
        x.requires_grad_(True)
        energy = self.energy(x)
        grad = torch.autograd.grad(energy.sum(), x, create_graph=False)[0]
        x.requires_grad_(False)
        return grad

    def sample(self):
        samples = []
        x_t = torch.randn((self.batch_size, FEAT_DIM), device=self.device)

        for t in range(self.num_steps):
            x_t = x_t.detach().clone().requires_grad_(True)
            g_t = self.grad_energy(x_t)
            noise = torch.randn_like(x_t)
            x_prime = x_t - (self.tau / 2) * g_t + torch.sqrt(torch.tensor(self.tau)) * noise
            x_prime = x_prime.detach().clone().requires_grad_(True)
            g_prime = self.grad_energy(x_prime)
            E_t = self.energy(x_t.detach())
            E_prime = self.energy(x_prime.detach())
            log_q_xt_given_xprime = - (1 / (4 * self.tau)) * ((x_t - (x_prime - (self.tau / 2) * g_prime)) ** 2).sum(dim=1)
            log_q_xprime_given_xt = - (1 / (4 * self.tau)) * ((x_prime - (x_t - (self.tau / 2) * g_t)) ** 2).sum(dim=1)
            log_alpha = (E_t.squeeze() - E_prime.squeeze()) + (log_q_xt_given_xprime - log_q_xprime_given_xt)
            alpha = torch.exp(torch.clamp(log_alpha, max=0.0))
            u = torch.rand_like(alpha)
            accept = (u < alpha).float().unsqueeze(1)
            x_t = accept * x_prime.detach() + (1 - accept) * x_t.detach()
            if t >= self.burn_in:
                samples.append(x_t.clone().detach())

        return torch.cat(samples, dim=0)

# --- Algo2 Sampler Class ---
class Algo2_Sampler:
    def __init__(self, dataset, model, num_steps=1000, tau=1e-3, burn_in=100, batch_size=64):
        self.dataset = dataset
        self.model = model.eval()
        self.num_steps = num_steps
        self.tau = tau
        self.burn_in = burn_in
        self.batch_size = batch_size
        self.data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.device = next(model.parameters()).device

    def energy(self, x):
        return self.model(x)

    def grad_energy(self, x):
        x.requires_grad = True
        energy = self.energy(x)
        grad = torch.autograd.grad(outputs=energy.sum(), inputs=x, create_graph=False)[0]
        x.requires_grad = False
        return grad

    def sample(self):
        samples = []
        x_t = torch.randn(self.batch_size, FEAT_DIM).to(self.device)
        start_time = time.time()

        for t in range(self.num_steps):
            g_t = self.grad_energy(x_t)
            noise = torch.randn_like(x_t)
            x_t = x_t - (self.tau / 2) * g_t + torch.sqrt(torch.tensor(self.tau)).to(self.device) * noise
            x_t = x_t.detach()

            if t == self.burn_in:
                burn_in_time = time.time() - start_time

            if t >= self.burn_in:
                samples.append(x_t.clone())

        all_samples = torch.cat(samples, dim=0)
        return all_samples, burn_in_time

# --- PCA Function ---
def pca(samples, n_components=2):
    samples_mean = samples.mean(dim=0)
    centered_samples = samples - samples_mean
    covariance_matrix = torch.cov(centered_samples.T)
    eigvals, eigvecs = torch.linalg.eigh(covariance_matrix)
    sorted_indices = torch.argsort(eigvals, descending=True)
    eigvecs = eigvecs[:, sorted_indices]
    pca_samples = torch.matmul(centered_samples, eigvecs[:, :n_components])
    return pca_samples

# --- Main Execution ---
if __name__ == "__main__":
    DATASET_PATH = r"C:\Users\hp\Downloads\A4_test_data.pt"
    MODEL_PATH = r"C:\Users\hp\Downloads\trained_model_weights.pth"

    model = EnergyRegressor(FEAT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    test_dataset = EnergyDataset(DATASET_PATH)

    # Algo-1
    print("\n--- Running Algo-1 Sampler ---")
    sampler1 = Algo1_Sampler(model, test_dataset, num_steps=500, tau=1e-3, burn_in=100, batch_size=64)
    start_time = time.time()
    samples1 = sampler1.sample()
    end_time = time.time()
    print(f"Algo-1 done in {end_time - start_time:.2f} seconds. Shape: {samples1.shape}")
    samples1_2d = pca(samples1, n_components=2).cpu().numpy()
    plt.figure(figsize=(8, 6))
    plt.scatter(samples1_2d[:, 0], samples1_2d[:, 1], s=15, alpha=0.6)
    plt.title("PCA of Algo-1 Samples")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Algo-2
    print("\n--- Running Algo-2 Sampler ---")
    sampler2 = Algo2_Sampler(test_dataset, model, num_steps=500, tau=1e-3, burn_in=100, batch_size=64)
    start_time = time.time()
    samples2, burn_in_time = sampler2.sample()
    end_time = time.time()
    print(f"Algo-2 done in {end_time - start_time:.2f} seconds. Shape: {samples2.shape}")
    samples2_2d = pca(samples2, n_components=2).cpu().numpy()
    plt.figure(figsize=(8, 6))
    plt.scatter(samples2_2d[:, 0], samples2_2d[:, 1], s=15, alpha=0.6)
    plt.title("PCA of Algo-2 Samples")
    plt.grid(True)
    plt.tight_layout()
    plt.show()