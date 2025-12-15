import numpy as np
import matplotlib.pyplot as plt

def branin_hoo(x):
    """Calculate the Branin-Hoo function value for given input."""
    x1, x2 = x
    a = 1.0
    b = 5.1 / (4 * np.pi**2)
    c = 5 / np.pi
    d = 6
    e = 10
    f = 1 / (8 * np.pi)
    return a * (x2 - b * x1**2 + c * x1 - d)**2 + e * (1 - f) * np.cos(x1) + e

# Kernel Functions
def rbf_kernel(x1, x2, length_scale=1.0, sigma_f=1.0):
    """Compute the RBF kernel for a set of points."""
    dist = np.linalg.norm(x1[:, np.newaxis] - x2, axis=2)
    return sigma_f**2 * np.exp(-0.5 * dist**2 / length_scale**2)

def matern_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, nu=1.5):
    """Compute the Matérn kernel (nu=1.5) for a set of points."""
    dist = np.linalg.norm(x1[:, np.newaxis] - x2, axis=2)
    return sigma_f**2 * (1 + np.sqrt(3) * dist / length_scale) * np.exp(-np.sqrt(3) * dist / length_scale)

def rational_quadratic_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, alpha=1.0):
    """Compute the Rational Quadratic kernel for a set of points."""
    dist = np.linalg.norm(x1[:, np.newaxis] - x2, axis=2)
    return sigma_f**2 * (1 + dist**2 / (2 * alpha * length_scale**2))**(-alpha)

def log_marginal_likelihood(x_train, y_train, kernel_func, length_scale, sigma_f, noise=1e-4):
    """Compute the log-marginal likelihood."""
    K = kernel_func(x_train, x_train, length_scale, sigma_f) + noise * np.eye(len(x_train))
    L = np.linalg.cholesky(K)
    y_train = y_train.reshape(-1, 1)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    log_likelihood = -0.5 * np.dot(y_train.T, alpha)
    log_likelihood -= np.sum(np.log(np.diagonal(L)))
    log_likelihood -= len(x_train) / 2 * np.log(2 * np.pi)
    return log_likelihood.flatten()[0]

def optimize_hyperparameters(x_train, y_train, kernel_func, noise=1e-4):
    """Optimize hyperparameters using grid search."""
    best_lml = -np.inf
    best_params = (1.0, 1.0, 1e-4)
    for l in [0.1, 0.5, 1.0, 2.0]:
        for sf in [0.1, 1.0, 2.0]:
            for n in [1e-5, 1e-4, 1e-3]:
                try:
                    lml = log_marginal_likelihood(x_train, y_train, kernel_func, l, sf, n)
                    if lml > best_lml:
                        best_lml = lml
                        best_params = (l, sf, n)
                except np.linalg.LinAlgError:
                    continue
    return best_params

def gaussian_process_predict(x_train, y_train, x_test, kernel_func, length_scale=1.0, sigma_f=1.0, noise=1e-4):
    """Perform GP prediction."""
    K = kernel_func(x_train, x_train, length_scale, sigma_f) + noise * np.eye(len(x_train))
    K_s = kernel_func(x_train, x_test, length_scale, sigma_f)
    K_ss = kernel_func(x_test, x_test, length_scale, sigma_f) + 1e-8 * np.eye(len(x_test))

    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))

    mu_s = K_s.T.dot(alpha)
    v = np.linalg.solve(L, K_s)
    cov_s = K_ss - v.T.dot(v)

    return mu_s.flatten(), np.sqrt(np.diag(cov_s))

# Acquisition Functions
def expected_improvement(mu, sigma, y_best, xi=0.01):
    """Compute Expected Improvement acquisition function."""
    sigma = sigma + 1e-9  # Avoid division by zero
    z = (mu - y_best - xi) / sigma
    # Approximate CDF (Phi) using sigmoid
    phi_cdf = 1 / (1 + np.exp(-1.702 * z))
    # Compute PDF (phi) using normal distribution
    phi_pdf = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    ei = (mu - y_best - xi) * phi_cdf + sigma * phi_pdf
    return ei

def probability_of_improvement(mu, sigma, y_best, xi=0.01):
    """Compute Probability of Improvement acquisition function."""
    sigma = sigma + 1e-9  # Avoid division by zero
    z = (mu - y_best - xi) / sigma
    # Approximate CDF (Phi) using sigmoid
    return 1 / (1 + np.exp(-1.702 * z))

def plot_graph(x1_grid, x2_grid, z_values, x_train, title, filename):
    """Create and save a contour plot."""
    plt.figure(figsize=(8, 6))
    plt.contourf(x1_grid, x2_grid, z_values, cmap='viridis', levels=50)
    plt.colorbar()
    plt.scatter(x_train[:, 0], x_train[:, 1], c='red', s=10, label='Train Points')
    plt.title(title)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.legend()
    plt.savefig(filename)
    plt.close()

def main():
    np.random.seed(0)
    n_samples_list = [10, 20, 50, 100]
    kernels = {
        'rbf': (rbf_kernel, 'RBF'),
        'matern': (matern_kernel, 'Matern (nu=1.5)'),
        'rational_quadratic': (rational_quadratic_kernel, 'Rational Quadratic')
    }
    acquisition_strategies = {
        'EI': expected_improvement,
        'PI': probability_of_improvement,
        'Random': None
    }
    
    # Prepare test grid
    x1_test = np.linspace(-5, 10, 100)
    x2_test = np.linspace(0, 15, 100)
    x1_grid, x2_grid = np.meshgrid(x1_test, x2_test)
    x_test = np.c_[x1_grid.ravel(), x2_grid.ravel()]
    true_values = np.array([branin_hoo([x1, x2]) for x1, x2 in x_test]).reshape(x1_grid.shape)
    
    for kernel_name, (kernel_func, kernel_label) in kernels.items():
        for n_samples in n_samples_list:
            # Generate initial training data
            x_train = np.random.uniform(low=[-5, 0], high=[10, 15], size=(n_samples, 2))
            y_train = np.array([branin_hoo(x) for x in x_train])
            
            # Optimize hyperparameters
            length_scale, sigma_f, noise = optimize_hyperparameters(x_train, y_train, kernel_func)
            
            for acq_name in acquisition_strategies:
                acq_func = acquisition_strategies[acq_name]
                x_train_current = x_train.copy()
                y_train_current = y_train.copy()
                best_y_values = []
                
                # Active learning loop
                for _ in range(5):  # 5 acquisition steps
                    if acq_name == 'Random':
                        # Random acquisition: sample from domain
                        next_x = np.random.uniform(low=[-5, 0], high=[10, 15], size=(1, 2))
                        next_y = branin_hoo(next_x[0])
                    else:
                        # Compute acquisition function
                        y_mean, y_std = gaussian_process_predict(
                            x_train_current, y_train_current, x_test, kernel_func, length_scale, sigma_f, noise
                        )
                        y_best = np.min(y_train_current)
                        acq_values = acq_func(y_mean, y_std, y_best)
                        next_idx = np.argmax(acq_values)
                        next_x = x_test[next_idx]
                        next_y = branin_hoo(next_x)
                    
                    # Update training data
                    x_train_current = np.vstack([x_train_current, next_x])
                    y_train_current = np.append(y_train_current, next_y)
                    best_y_values.append(np.min(y_train_current))
                
                # Final GP prediction after acquisitions
                y_mean, y_std = gaussian_process_predict(
                    x_train_current, y_train_current, x_test, kernel_func, length_scale, sigma_f, noise
                )
                y_mean_grid = y_mean.reshape(x1_grid.shape)
                y_std_grid = y_std.reshape(x1_grid.shape)
                
                # Plotting
                acq_label = f', Acq={acq_name}' if acq_name != 'None' else ''
                plot_graph(x1_grid, x2_grid, true_values, x_train_current,
                          f'True Branin-Hoo (n={n_samples}, {kernel_label}{acq_label})',
                          f'true_{kernel_name}_n{n_samples}_{acq_name}.png')
                plot_graph(x1_grid, x2_grid, y_mean_grid, x_train_current,
                          f'GP Mean (n={n_samples}, {kernel_label}{acq_label})',
                          f'mean_{kernel_name}_n{n_samples}_{acq_name}.png')
                plot_graph(x1_grid, x2_grid, y_std_grid, x_train_current,
                          f'GP Std Dev (n={n_samples}, {kernel_label}{acq_label})',
                          f'std_{kernel_name}_n{n_samples}_{acq_name}.png')

if __name__ == "__main__":
    main()