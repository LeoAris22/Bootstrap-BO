import warnings

import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.stats import qmc
from test_problems import get_problems

warnings.filterwarnings("ignore")


def generate_k_schedule_symmetric(batch_size):
    return np.linspace(0, 2, batch_size + 2)[1:-1]


if __name__ == "__main__":
    # q = 4, 16, 64
    batch_size = 4
    # 'Ellipsoid','Rosenbrock','Ackley','Rastrigin','Griewank'
    fun_name = "Ackley"
    # num_vari = 2, 4, 6, 10, 20
    num_vari = 2
    num_initial = 2 * num_vari
    max_evaluation = num_initial + 128
    algo_name = "BootstrapBO"
    power_k_schedule = generate_k_schedule_symmetric(batch_size)

    obj_fun = get_problems(fun_name, num_vari)
    bounds = obj_fun.bounds
    sampler = qmc.LatinHypercube(d=num_vari)
    train_x = torch.from_numpy(sampler.random(n=num_initial)).to(dtype=bounds.dtype)
    train_x = train_x * (bounds[1] - bounds[0]) + bounds[0]
    train_y = obj_fun(train_x).unsqueeze(-1)

    iteration = 0
    evaluation = train_x.shape[0]
    best_y = train_y.max()
    print(f"{algo_name} on {num_vari}-D {fun_name}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-best_y.item():0.2f}")

    while evaluation < max_evaluation:
        y_min, y_max = train_y.min(), train_y.max()
        utility_base_global = (train_y - y_min) / (y_max - y_min + 1e-9)
        best_x = train_x[train_y.argmax()]
        progress = (evaluation - num_initial) / max(max_evaluation - batch_size - num_initial, 1)
        progress = max(0.0, min(1.0, float(progress)))
        radius_ratio = 1.0 - 0.9 * progress
        radius = radius_ratio * (bounds[1] - bounds[0]) / 2.0
        local_bounds = torch.stack([torch.max(bounds[0], best_x - radius), torch.min(bounds[1], best_x + radius)])

        batch_candidates = []
        n_samples = train_x.shape[0]
        for k_value in power_k_schedule:
            bootstrap_indices = torch.randint(0, n_samples, (n_samples,))
            train_x_member = train_x[bootstrap_indices]
            utility_member = utility_base_global[bootstrap_indices] ** float(k_value)
            model = SingleTaskGP(
                train_X=train_x_member,
                train_Y=utility_member,
                train_Yvar=torch.full_like(utility_member, 1e-6),
                input_transform=Normalize(d=num_vari),
            )
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)
            acq_fun = ExpectedImprovement(model=model, best_f=utility_member.max())
            new_x, _ = optimize_acqf(
                acq_function=acq_fun,
                bounds=local_bounds,
                q=1,
                num_restarts=20,
                raw_samples=1024,
            )
            batch_candidates.append(new_x)

        new_x = torch.cat(batch_candidates, dim=0)
        new_x = torch.max(torch.min(new_x, bounds[1]), bounds[0])
        new_y = obj_fun(new_x).unsqueeze(-1)
        train_x = torch.cat([train_x, new_x])
        train_y = torch.cat([train_y, new_y])
        best_y = train_y.max()
        evaluation = train_x.shape[0]
        iteration += 1
        print(f"{algo_name} on {num_vari}-D {fun_name}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-best_y.item():0.2f}")
