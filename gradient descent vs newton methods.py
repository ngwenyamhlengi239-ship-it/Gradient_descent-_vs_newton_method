"""
Ridge (L2) linear regression: Newton's method vs mini-batch SGD.
Data sizes compared: 200 and 2000 samples. Timing: time.perf_counter().

Cost:      J(w) = (1/2n) * ||X w - y||^2 + (lambda/2) * w^T M w
Gradient:  (1/n) * X^T (X w - y) + lambda * M * w
Hessian:   (1/n) * X^T X + lambda * M
M = diag(0, 1, ..., 1)  -> the bias weight is not penalized.
"""
import time
import numpy as np


class Dataset:
    """Deterministic data built from np.arange (no random numbers)."""

    def __init__(self, n_samples, step=1, periods=(2, 3, 5, 7, 11)):
        self.n_samples = n_samples
        self.step = step
        self.periods = periods
        self.X = None
        self.y = None

    def build(self):
        base = np.arange(0, self.n_samples * self.step, self.step)
        columns = [np.ones(self.n_samples)]
        for p in self.periods:
            col = (base % p).astype(float)
            columns.append((col - col.mean()) / col.std())
        self.X = np.column_stack(columns)
        true_w = np.arange(1, self.X.shape[1] + 1).astype(float)
        self.y = self.X.dot(true_w)
        return self


class RidgeProblem:
    """Cost, gradient and Hessian of ridge regression."""

    def __init__(self, X, y, reg):
        self.X = X
        self.y = y
        self.reg = reg
        self.mask = np.ones(X.shape[1])
        self.mask[0] = 0.0  # bias is not regularized

    def cost(self, w):
        residual = self.X.dot(w) - self.y
        data_term = np.sum(residual ** 2) / (2.0 * len(self.y))
        reg_term = 0.5 * self.reg * np.sum(self.mask * w ** 2)
        return data_term + reg_term

    def gradient(self, w, X, y):
        """Works on any rows (X, y): the full data or one mini-batch."""
        residual = X.dot(w) - y
        return X.T.dot(residual) / len(y) + self.reg * self.mask * w

    def hessian(self):
        return self.X.T.dot(self.X) / len(self.y) + self.reg * np.diag(self.mask)


class Optimizer:
    """Shared timing and result storage. Subclasses implement run()."""

    name = "Optimizer"

    def __init__(self, problem, tol):
        self.problem = problem
        self.tol = tol
        self.weights = None
        self.iterations = 0
        self.elapsed = 0.0

    def converged(self, w):
        full_grad = self.problem.gradient(w, self.problem.X, self.problem.y)
        return np.linalg.norm(full_grad) < self.tol

    def run(self):
        raise NotImplementedError

    def fit(self):
        start = time.perf_counter()
        self.weights, self.iterations = self.run()
        self.elapsed = time.perf_counter() - start
        return self


class NewtonMethod(Optimizer):
    """w <- w - H^{-1} * gradient (uses the Hessian)."""

    name = "Newton"

    def __init__(self, problem, tol=1e-6, max_iter=100):
        Optimizer.__init__(self, problem, tol)
        self.max_iter = max_iter

    def run(self):
        hess = self.problem.hessian()
        w = np.zeros(self.problem.X.shape[1])
        for i in range(self.max_iter):
            if self.converged(w):
                return w, i
            grad = self.problem.gradient(w, self.problem.X, self.problem.y)
            w = w - np.linalg.solve(hess, grad)
        return w, self.max_iter


class MiniBatchSGD(Optimizer):
    """w <- w - lr * gradient on one mini-batch. Iterations = epochs."""

    name = "Mini-batch SGD"

    def __init__(self, problem, learning_rate=0.05, batch_size=20,
                 tol=1e-3, max_epochs=5000):
        Optimizer.__init__(self, problem, tol)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs

    def run(self):
        X, y = self.problem.X, self.problem.y
        w = np.zeros(X.shape[1])
        for epoch in range(self.max_epochs):
            if self.converged(w):
                return w, epoch
            for start in range(0, len(y), self.batch_size):
                stop = start + self.batch_size
                grad = self.problem.gradient(w, X[start:stop], y[start:stop])
                w = w - self.learning_rate * grad
        return w, self.max_epochs


class Benchmark:
    """Times each optimizer on the same data and prints a table."""

    def __init__(self, n_samples, reg=0.01, repeats=5):
        self.n_samples = n_samples
        self.reg = reg
        self.repeats = repeats

    def run(self):
        data = Dataset(self.n_samples).build()
        problem = RidgeProblem(data.X, data.y, self.reg)
        optimizers = [MiniBatchSGD(problem), NewtonMethod(problem)]

        print("n = %d samples, %d features" % (self.n_samples, data.X.shape[1]))
        print("%-16s %10s %14s %12s" % ("Method", "Iterations", "Avg time (s)", "Final cost"))
        best_name, best_time = None, None
        for opt in optimizers:
            total = 0.0
            for _ in range(self.repeats):
                total += opt.fit().elapsed
            avg = total / self.repeats
            print("%-16s %10d %14.6f %12.6f" % (
                opt.name, opt.iterations, avg, problem.cost(opt.weights)))
            if best_time is None or avg < best_time:
                best_name, best_time = opt.name, avg
        print("Fastest: %s\n" % best_name)


def main():
    for n in (200, 2000):
        Benchmark(n).run()


if __name__ == "__main__":
    main()