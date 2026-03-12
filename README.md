# mcoptions
# Derivative Pricing using a Monte Carlo Simulation

### Project Objective
Implementing a Monte Carlo simulation to price European options using stochastic processes. This project is meant to be a practical application of the concepts I am learning from greenbook
### Current Implementation
- **Data Pipeline**: Incorporating historical OHLCV data from the yfinance API.
- **Volatility**: Calculating annualized realized volatility from log-returns.
- **Engine** Vectorized Geometric Brownian Motion (GBM) simulation using NumPy.
- **Variance Reduction:** Implementation of **Antithetic Variates** to improve convergence rates.

### Project Roadmap (In Progress)
- [ ] **Convergence Analysis:** Script to visualize how standard error decreases as $N$ increases.
- [ ] **Greeks Calculation:** Implementing finite difference methods to calculate delta and vega.
- [ ] **Black-Scholes Validation:** Comparing simulation results against the black scholes model.

### How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run simulation: `python pricing.py`
