"""Shared test-problem definitions compatible with old and new BoTorch APIs."""

import inspect
from pathlib import Path
from typing import Optional

import torch
from botorch.test_functions.synthetic import (
    Ackley,
    Branin,
    Cosine8,
    DixonPrice,
    EggHolder,
    Griewank,
    Hartmann,
    Levy,
    Michalewicz,
    Rastrigin,
    Rosenbrock,
    Shekel,
    SixHumpCamel,
    StyblinskiTang,
    SyntheticTestFunction,
    ThreeHumpCamel,
)
from scipy.io import loadmat
from torch import Tensor


try:
    _SYNTHETIC_INIT_SUPPORTS_DTYPE = (
        "dtype" in inspect.signature(SyntheticTestFunction.__init__).parameters
    )
except (TypeError, ValueError):
    _SYNTHETIC_INIT_SUPPORTS_DTYPE = False

_SYNTHETIC_ABSTRACT_METHODS = getattr(
    SyntheticTestFunction, "__abstractmethods__", frozenset()
)


class _CompatibleSyntheticTestFunction(SyntheticTestFunction):
    """Bridge the BoTorch ``evaluate_true`` API transition.

    BoTorch 0.8-0.10 requires subclasses to implement ``evaluate_true`` and
    does not accept ``dtype`` in ``SyntheticTestFunction.__init__``. Modern
    BoTorch requires ``_evaluate_true`` and uses its public ``evaluate_true``
    method for input validation. The public method is therefore supplied only
    when the loaded parent class marks it as abstract.
    """

    def __init__(
        self,
        noise_std: Optional[float] = None,
        negate: bool = False,
        bounds: Optional[list[tuple[float, float]]] = None,
        dtype: torch.dtype = torch.double,
    ) -> None:
        kwargs = {
            "noise_std": noise_std,
            "negate": negate,
            "bounds": bounds,
        }
        if _SYNTHETIC_INIT_SUPPORTS_DTYPE:
            kwargs["dtype"] = dtype
        super().__init__(**kwargs)

    def _evaluate_impl(self, X: Tensor) -> Tensor:
        raise NotImplementedError

    def _evaluate_true(self, X: Tensor) -> Tensor:
        return self._evaluate_impl(X)

    if "evaluate_true" in _SYNTHETIC_ABSTRACT_METHODS:

        def evaluate_true(self, X: Tensor) -> Tensor:
            return self._evaluate_impl(X)


class SumSquares(_CompatibleSyntheticTestFunction):
    def __init__(
        self,
        dim: int = 2,
        noise_std: Optional[float] = None,
        negate: bool = False,
        bounds: Optional[list[tuple[float, float]]] = None,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.dim = dim
        self.continuous_inds = list(range(dim))
        if bounds is None:
            bounds = [(-5.12, 5.12) for _ in range(self.dim)]
        self._optimizers = [tuple(0.0 for _ in range(self.dim))]
        super().__init__(
            noise_std=noise_std,
            negate=negate,
            bounds=bounds,
            dtype=dtype,
        )

    def _evaluate_impl(self, X: Tensor) -> Tensor:
        weights = torch.arange(
            1, self.dim + 1, device=X.device, dtype=X.dtype
        )
        return -torch.sum(weights * X.square(), dim=-1)


class GPMean(_CompatibleSyntheticTestFunction):
    def __init__(
        self,
        dim: int = 2,
        noise_std: Optional[float] = None,
        negate: bool = False,
        bounds: Optional[list[tuple[float, float]]] = None,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.dim = dim
        self.continuous_inds = list(range(dim))
        data_path = (
            Path(__file__).resolve().parent
            / "test_problems"
            / f"gp_mean_data_{dim}d.mat"
        )
        load_data = loadmat(str(data_path))
        self.L = load_data["L"]
        self.x = load_data["x"]
        self.y = load_data["y"]
        if bounds is None:
            bounds = [(0.0, 1.0) for _ in range(self.dim)]
        self._optimizers = [tuple(0.0 for _ in range(self.dim))]
        super().__init__(
            noise_std=noise_std,
            negate=negate,
            bounds=bounds,
            dtype=dtype,
        )

    def _evaluate_impl(self, X: Tensor) -> Tensor:
        batch_shape = X.shape[:-1]
        X_flat = X.reshape(-1, self.dim)
        x = torch.from_numpy(self.x).to(device=X.device, dtype=X.dtype)
        y = torch.from_numpy(self.y).to(device=X.device, dtype=X.dtype)
        L = torch.from_numpy(self.L).to(device=X.device, dtype=X.dtype)
        num_x = X_flat.shape[0]
        num_reference = x.shape[0]
        scale = torch.ones(
            (1, self.dim), device=X.device, dtype=X.dtype
        )
        temp1 = (
            torch.sum(X_flat.square() * 10 * scale, dim=-1)
            .unsqueeze(-1)
            .repeat(1, num_reference)
        )
        temp2 = (
            torch.sum(x.square() * 10 * scale, dim=-1)
            .unsqueeze(-1)
            .repeat(1, num_x)
        )
        R = torch.exp(
            -(
                temp1
                + temp2.T
                - 2 * torch.matmul(X_flat * 10 * scale, x.T)
            )
        ).T
        f = torch.matmul(
            R.T,
            torch.matmul(
                torch.linalg.pinv(L.T),
                torch.matmul(torch.linalg.pinv(L), y),
            ),
        ).squeeze(-1)
        return (-f).reshape(batch_shape)


class Schwefel(_CompatibleSyntheticTestFunction):
    def __init__(
        self,
        dim: int = 2,
        noise_std: Optional[float] = None,
        negate: bool = False,
        bounds: Optional[list[tuple[float, float]]] = None,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.dim = dim
        self.continuous_inds = list(range(dim))
        if bounds is None:
            bounds = [(-500.0, 500.0) for _ in range(self.dim)]
        self._optimizers = [tuple(420.9687 for _ in range(self.dim))]
        super().__init__(
            noise_std=noise_std,
            negate=negate,
            bounds=bounds,
            dtype=dtype,
        )

    def _evaluate_impl(self, X: Tensor) -> Tensor:
        f = 418.9829 * self.dim - torch.sum(
            X * torch.sin(torch.sqrt(torch.abs(X))), dim=-1
        )
        return -f


class Trid(_CompatibleSyntheticTestFunction):
    def __init__(
        self,
        dim: int = 2,
        noise_std: Optional[float] = None,
        negate: bool = False,
        bounds: Optional[list[tuple[float, float]]] = None,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.dim = dim
        self.continuous_inds = list(range(dim))
        if bounds is None:
            bounds = [
                (-float(self.dim**2), float(self.dim**2))
                for _ in range(self.dim)
            ]
        self._optimizers = [
            tuple(i * (self.dim + 1 - i) for i in range(self.dim))
        ]
        super().__init__(
            noise_std=noise_std,
            negate=negate,
            bounds=bounds,
            dtype=dtype,
        )

    def _evaluate_impl(self, X: Tensor) -> Tensor:
        weights = torch.arange(
            2, self.dim + 1, device=X.device, dtype=X.dtype
        )
        f = torch.sum((X - 1).square(), dim=-1) - torch.sum(
            weights * X[..., 1:] * X[..., :-1], dim=-1
        )
        return -f


PROBLEM_ALIASES = {
    "Ellipsoid": "SumSquares",
}


def get_problems(name: str, dim: int):
    name = PROBLEM_ALIASES.get(name, name)
    if name == "Branin":
        return Branin(negate=True)
    elif name == "ThreeHumpCamel":
        return ThreeHumpCamel(negate=True)
    elif name == "SixHumpCamel":
        return SixHumpCamel(negate=True)
    elif name == "Ackley":
        return Ackley(dim=dim, negate=True)
    elif name == "Cosine8":
        return Cosine8(dim=dim, negate=True)
    elif name == "DixonPrice":
        return DixonPrice(dim=dim, negate=True)
    elif name == "Griewank":
        return Griewank(dim=dim, negate=True)
    elif name == "Hartmann3":
        return Hartmann(dim=3, negate=True)
    elif name == "Levy":
        return Levy(dim=dim, negate=True)
    elif name == "Michalewicz":
        return Michalewicz(dim=dim, negate=True)
    elif name == "Rastrigin":
        return Rastrigin(dim=dim, negate=True)
    elif name == "Rosenbrock":
        return Rosenbrock(dim=dim, negate=True)
    elif name == "StyblinskiTang":
        return StyblinskiTang(dim=dim, negate=True)
    elif name == "SumSquares":
        return SumSquares(dim=dim)
    elif name == "GPMean":
        return GPMean(dim=dim)
    elif name == "Trid":
        return Trid(dim=dim)
    elif name == "Schwefel":
        return Schwefel(dim=dim)
    elif name == "Eggholder":
        return EggHolder(negate=True)
    elif name == "Hartmann6":
        return Hartmann(dim=6, negate=True)
    elif name == "Shekel":
        return Shekel(negate=True)


def _get_qlog_expected_improvement():
    try:
        from botorch.acquisition import qLogExpectedImprovement

        return qLogExpectedImprovement
    except ImportError:
        try:
            from botorch.acquisition.logei import qLogExpectedImprovement

            return qLogExpectedImprovement
        except ImportError as exc:
            raise ImportError(
                "The loaded BoTorch version does not provide "
                "qLogExpectedImprovement."
            ) from exc


def get_acq_fun(name: str, model, fmin):
    if name == "EI":
        from botorch.acquisition import ExpectedImprovement

        return ExpectedImprovement(model=model, best_f=fmin)
    elif name == "qEI":
        from botorch.acquisition import qExpectedImprovement
        from botorch.sampling import SobolQMCNormalSampler

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([1024]))
        return qExpectedImprovement(model=model, best_f=fmin, sampler=sampler)
    elif name == "qlogEI":
        from botorch.sampling import SobolQMCNormalSampler

        qlog_expected_improvement = _get_qlog_expected_improvement()
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([1024]))
        return qlog_expected_improvement(
            model=model, best_f=fmin, sampler=sampler
        )
