# Volatility Surfaces Research Project

**Financial Derivatives Research Program**
Michigan State University | Jan 2025 – May 2025
Research Assistant | Supervisor: Prof. Gábor Francsics

## Overview

This repository contains the implementation and validation of option pricing models, focusing on the limitations of the Black-Scholes framework and the flexibility of the Carr-Pelts parametric volatility model.

## Key Research Components

### 1. Black-Scholes Model Validation
- Implementation of closed-form pricing formulas
- Implied volatility extraction via numerical root-finding
- Identification of limitations: constant volatility assumption fails in real markets

### 2. Carr-Pelts Model Framework
- **τ(t)**: Piecewise cumulative volatility function capturing time-varying market conditions
- **h(x)**: Piecewise quadratic convex function modeling non-Gaussian return distributions
- Flexible parametric framework for volatility surface representation

### 3. Empirical Validation
- Real market data: 13,953 S&P 500 European options (OptionMetrics IvyDB via WRDS)
- Automated data retrieval and filtering system
- Model calibration and out-of-sample validation

### 4. Mathematical Verification
- Proof that Carr-Pelts reduces to Black-Scholes under specific parameterizations
- Numerical verification of core mathematical relationships
- Validation of piecewise function construction algorithms

## Repository Structure

```
VolatilitySurfaces/
│
├── README.md                          # This file
├── RESEARCH_WALKTHROUGH.md            # Detailed walkthrough (maps to resume bullets)
│
├── blackscholes.py                    # Black-Scholes implementation
├── carrpelts.py                       # Carr-Pelts model (τ and h functions)
├── real_data.py                       # S&P 500 calibration example
├── plots.py                           # Visualization utilities
├── tests_examples.py                  # Mathematical verification tests
├── demo.py                            # Interactive demonstration script
│
└── data/
    ├── search.py                      # Automated options data retrieval
    └── Options_prices_US_Canada.csv   # Market data (13,953 contracts)
```

## Quick Start

### Installation

```bash
# Install required dependencies
pip install numpy scipy pandas matplotlib
```

### Running the Demo

```bash
# Full demonstration covering all research components
python demo.py

# This will:
# 1. Validate Black-Scholes implementation
# 2. Demonstrate Carr-Pelts τ(t) and h(x) construction
# 3. Show data retrieval from S&P 500 dataset
# 4. Calibrate model to real market data
# 5. Generate visualization (calibration_results.png)
```

### Individual Components

```bash
# Test Black-Scholes implementation
python -c "from blackscholes import *; \
           print('BS Price:', black_scholes_call_price(0.5, 25, 32, 0.05, 0.3)); \
           print('IV:', black_scholes_implied_volatility(0.5, 25, 32, 0.05, 7.9))"

# Query S&P 500 options data
python -c "from data.search import search_options; \
           data = search_options(strike_price=2365); \
           print(data[['expiration', 'strike', 'ask']].head())"

# Run verification tests
python tests_examples.py

# Generate calibration plots
python real_data.py
```

## Key Results

### Black-Scholes Limitations Identified
- ✅ Validated closed-form solution mathematically
- ❌ Constant volatility assumption: σ ≠ σ(K,T) in real markets
- ❌ Gaussian returns assumption: market exhibits fat tails and skewness

### Carr-Pelts Model Performance
- **Training fit:** Exact interpolation of calibration points
- **Test accuracy:** < 5% average prediction error on out-of-sample data
- **Flexibility:** Piecewise structure captures volatility smiles/skews

### Mathematical Verification
- ✅ Carr-Pelts generalizes Black-Scholes (verified numerically)
- ✅ Normalization constraint holds: ∫ exp(-h(x)) dx = 1
- ✅ Implied volatility extraction formula validated

## Research Walkthrough

For a detailed explanation of each component mapped to resume bullet points, see:

**[RESEARCH_WALKTHROUGH.md](RESEARCH_WALKTHROUGH.md)**

This document provides:
- Theory background for each model
- Line-by-line code explanations
- Demonstration scripts
- Interview talking points
- Mathematical notation reference

## Presentation

Research findings presented at:
- **Event:** Discovering America Program
- **Institution:** Michigan State University
- **Date:** Spring 2025

## Technologies Used

- **Python 3.x**: Core implementation language
- **NumPy**: Array operations and numerical computing
- **SciPy**: Optimization (root-finding), integration, statistical functions
- **Pandas**: Data manipulation and filtering
- **Matplotlib**: Visualization and plotting
- **OptionMetrics IvyDB**: Market data source (via WRDS)

## Mathematical Framework

### Black-Scholes Formula
```
C(S,t) = S·N(d₁) - K·e^(-rT)·N(d₂)

where:
d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
d₂ = d₁ - σ√T
```

### Carr-Pelts Formula
```
C(K,T) = e^(-rT) · [F·ω(z + τ(T)) - K·ω(z)]

where:
- z solves: h(z + τ(T)) - h(z) = ln(F/K)
- ω(z) = ∫_{-∞}^z exp(-h(x)) dx
- τ(t) = √[Σᵢ σᵢ²·Δtᵢ]  (from IV term structure)
- h(x) = piecewise quadratic convex function
```

## Citation

If you use this code or reference this research, please cite:

```
@misc{volatilitysurfaces2025,
  title={Validation and Extension of Option Pricing Models: From Black-Scholes to Carr-Pelts},
  author={[Your Name]},
  year={2025},
  institution={Michigan State University},
  supervisor={Prof. Gábor Francsics}
}
```

## License

This research code is provided for educational and academic purposes.

## Contact

For questions about this research:
- **Student:** [Your Name]
- **Email:** [Your Email]
- **Supervisor:** Prof. Gábor Francsics
- **Institution:** Michigan State University, Department of Mathematics

---

**Keywords:** Options Pricing, Volatility Surface, Black-Scholes, Carr-Pelts, Implied Volatility, Mathematical Finance, Quantitative Finance, S&P 500, OptionMetrics
