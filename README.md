# Ridge Regression: Newton vs Mini-Batch SGD

This project compares Newton's method and mini-batch stochastic gradient descent for ridge regression using NumPy.

The benchmark uses deterministic datasets containing 200 and 2,000 samples.

## Features

- Ridge regression implemented from scratch with NumPy
- Newton optimization
- Mini-batch stochastic gradient descent
- Deterministic synthetic dataset generation
- L2 regularization
- Unregularized bias weight
- Execution-time benchmarking
- Iteration and final-cost comparison

## Cost Function

```text
J(w) = (1 / 2n) ||Xw - y||² + (λ / 2) wᵀMw
```

Where:

- `X` contains the feature and bias columns
- `y` is the target vector
- `λ` is the regularization strength
- `M` penalizes feature weights but not the bias
- `n` is the number of samples

## Requirements

Install NumPy:

```bash
pip install numpy
```

## Run the Project

```bash
python "gradient descent vs newton methods.py"
```

## How It Works

### Dataset

The `Dataset` class creates a deterministic NumPy array and generates features from periodic values:

```python
np.arange(0, n_samples * step, step)
```

It does not use random numbers.

### RidgeProblem

The `RidgeProblem` class calculates:

- The ridge cost
- The gradient
- The Hessian

The Hessian is:

```text
H = (1/n) XᵀX + λM
```

### Newton Method

Newton's method calculates:

```text
w = w - H⁻¹ gradient
```

It uses the complete dataset for every update.

### Mini-Batch SGD

Mini-batch SGD processes one batch at a time:

```text
w = w - learning_rate × gradient
```

Each complete pass through the data is one epoch.

## Benchmark Settings

The benchmark compares both methods on:

- 200 samples
- 2,000 samples
- 5 repetitions
- Regularization value: `0.01`
- Mini-batch size: `20`
- Mini-batch learning rate: `0.05`
- Maximum epochs: `5,000`
- Maximum Newton iterations: `100`

## Output

The program prints a table containing:

- Dataset size
- Optimization method
- Number of iterations or epochs
- Average execution time
- Final cost
- Fastest method

## Notes

- Newton's method generally converges in fewer iterations.
- Mini-batch SGD is usually less expensive per iteration.
- Execution time depends on dataset size and hardware.
- The bias parameter is not regularized.
- The methods are benchmarked using `time.perf_counter()`.
