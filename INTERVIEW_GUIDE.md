# Interview Quick Reference Guide

## Resume Bullet Point Breakdown

Use this guide to quickly navigate to relevant code and explain your work during interviews.

---

## Bullet 1: Black-Scholes Validation

**Resume Text:**
> "Validated Black-Scholes partial differential equations and closed-form solutions, identifying limitations under constant volatility and Gaussian noise assumptions for European option pricing"

### What to Say

**Opening:**
"I implemented the Black-Scholes option pricing model from scratch in Python, validating both the closed-form solution and the implied volatility extraction algorithm."

**Technical Details:**
1. **Implementation:** `blackscholes.py:5-24`
   - "I coded the analytical formula: C = S·N(d₁) - K·e^(-rT)·N(d₂)"
   - "Used scipy's normal CDF for probability calculations"

2. **Inverse Problem:** `blackscholes.py:26-39`
   - "Implemented numerical root-finding to extract implied volatility from market prices"
   - "This is the inverse problem: given price, find σ"

3. **Validation:** `tests_examples.py:5-9`
   - "Verified against known test cases"
   - "Example: Strike $25, Stock $32, 6 months → IV ≈ 26.16%"

**Limitations Identified:**
1. **Constant Volatility:**
   - "But when I analyzed real S&P 500 data, I found σ varies with strike and maturity"
   - "This creates the volatility smile/skew we see in markets"
   - **Data evidence:** 13,953 SPX options show varying IVs at same expiry

2. **Gaussian Assumption:**
   - "Black-Scholes assumes log-normal stock prices, but markets have fat tails"
   - "The 2008 crash and other events are far more likely than a normal distribution predicts"

**Show in Code:**
```python
# Run this in interview
from blackscholes import *
price = black_scholes_call_price(0.5, 25, 32, 0.05, 0.3)  # → $7.90
iv = black_scholes_implied_volatility(0.5, 25, 32, 0.05, 7.9)  # → 0.30
print(f"Price: ${price:.2f}, IV: {iv*100:.1f}%")
```

---

## Bullet 2: Carr-Pelts Model Framework

**Resume Text:**
> "Analyzed Carr-Pelts parametric volatility model framework by implementing piecewise functions τ(t) and h(t) to capture non-stationary, non-Gaussian market volatility structures"

### What to Say

**Opening:**
"To address Black-Scholes' limitations, I implemented the Carr-Pelts model, which uses two parametric functions to create flexible volatility surfaces."

**Technical Details:**

### Function 1: τ(t) - Cumulative Volatility

**Implementation:** `carrpelts.py:58-80`

**What it does:**
- "τ(t) captures **time-varying volatility** - how volatility changes over time"
- "It's constructed from the term structure of implied volatilities"
- "Formula: τ²(T) = Σᵢ σᵢ²·Δtᵢ (accumulates variance over time intervals)"

**Why it matters:**
- "This handles **non-stationary** volatility - volatility regimes that change"
- "For example, pre-FOMC vs post-FOMC periods have different volatility levels"

**Show in Code:**
```python
# Example construction
expiries = [0, 0.1, 0.25, 0.5]  # Time points
vols = [0.25, 0.28, 0.30]        # IV at each interval
tau = find_tau(expiries, vols)   # Creates piecewise function
print(f"τ(0.15) = {tau(0.15):.4f}")  # Evaluate at any time
```

### Function 2: h(x) - Shape Function

**Implementation:** `carrpelts.py:82-115`

**What it does:**
- "h(x) is a **piecewise quadratic convex function** that models the distribution of returns"
- "Each piece: h(x) = a + b(x - node) + (1/2c)(x - node)²"
- "I ensure C¹ continuity (smooth derivatives at breakpoints)"

**Why it matters:**
- "This captures **non-Gaussian distributions** - fat tails, skewness"
- "By adjusting the c parameters, I can make tails fatter or thinner"
- "More flexible than h(x) = x²/2 (which gives Black-Scholes)"

**Normalization:**
- "I enforce ∫ exp(-h(x)) dx = 1 to ensure it's a proper probability distribution"
- "This is done numerically using scipy's integration routines"

**Show in Code:**
```python
# Example: symmetric 7-node structure
nodes = [-inf, -2, -1, 0, 1, 2, inf]
c_list = [1, 1, 1, 1, 1, 1]  # Curvature parameters
h = find_h(nodes, a=0.5*log(2π), b=1, c_list)
print(f"h(0) = {h(0):.4f}, h(2) = {h(2):.4f}")  # Evaluate at any x
```

**Combined Power:**
- "Together, τ(t) and h(x) create a **flexible volatility surface**"
- "This framework can capture smiles, skews, and term structure simultaneously"

---

## Bullet 3: Python Scripts & Data Retrieval

**Resume Text:**
> "Developed Python scripts to verify core mathematical relationships in the Carr-Pelts model and automated data retrieval of S&P 500 European options using OptionMetrics IvyDB (via WRDS) for model calibration"

### What to Say

**Opening:**
"I built a comprehensive testing and data pipeline to validate the mathematics and calibrate models to real market data."

### Part A: Mathematical Verification

**Implementation:** `tests_examples.py`

**Key Tests:**

1. **Carr-Pelts → Black-Scholes Reduction** (lines 23-31)
   ```python
   # When h(x) = x²/2 and τ(T) = σ√T, should match BS exactly
   h_bs = lambda x: (x**2 + log(2π))/2
   tau_bs = lambda T: 0.3 * sqrt(T)

   bs_price = black_scholes_call_price(0.5, 35, 32, 0.05, 0.3)
   cp_price = carr_pelts_price(h_bs, tau_bs, 0.5, 35, 32, 0.05)
   # These should be equal → validates implementation
   ```
   - "This proves Carr-Pelts is a **generalization** of Black-Scholes"

2. **Normalization Constraint** (line 41)
   ```python
   # Verify ∫ exp(-h(x)) dx = 1
   integral = quad(lambda x: exp(-h(x)), -inf, inf)[0]
   # Should equal 1.0 within numerical tolerance
   ```

3. **IV Extraction** (line 32)
   ```python
   # Formula: σ = √[2·τ'(T)·(h'(z+τ) - h'(z))]
   sigma = carr_pelts_volatility(h, tau, T, K, S, r)
   # Should recover input volatility
   ```

**What to emphasize:**
- "I didn't just implement the formulas - I **verified the mathematical theory**"
- "These tests caught bugs early and gave me confidence in the results"

### Part B: Data Retrieval System

**Implementation:** `data/search.py`

**Dataset:**
- **Source:** OptionMetrics IvyDB via Wharton Research Data Services (WRDS)
- **Asset:** S&P 500 Index (SPX)
- **Date:** March 30, 2017
- **Size:** 13,953 options contracts
- **Underlying:** $2,368.06

**Search Function:**
```python
def search_options(
    option_type="E",      # European
    strike_price=None,    # Filter by strike
    put_call="C",         # Calls or puts
    expiration_date=None  # Specific maturity
):
    # Returns filtered pandas DataFrame
```

**Usage Example:**
```python
# Get all European calls at strike $2365
data = search_options(strike_price=2365)
# Returns: date, expiration, strike, ask, bid, volume, open interest
```

**Calibration Workflow:**
```
1. Query data: search_options(strike_price=2365)
2. Select maturities: 1, 8, 14, 22, 29 days
3. Extract prices: $6.80, $13.10, $16.80, $21.50, $26.50
4. Feed to model: carr_pelts_model(...)
5. Validate: Compare to held-out test data
```

**What to emphasize:**
- "I built an automated pipeline - no manual data entry"
- "This made it easy to test different strikes and maturities"
- "The data is real market prices, not simulated"

---

## Bullet 4: Research Presentation

**Resume Text:**
> "Presented research findings at Discovering America Program at Michigan State University"

### What to Say

**Opening:**
"I presented this research at MSU's Discovering America Program, focusing on three key findings."

### Key Finding 1: Black-Scholes Fails in Practice

**Evidence:**
- "Analyzed 13,953 S&P 500 options contracts"
- "Observed volatility surface: σ varies with both strike and maturity"
- "This directly violates the constant σ assumption"

**Implication:**
- "Mispricing risk for traders using Black-Scholes"
- "Need for more sophisticated models"

### Key Finding 2: Carr-Pelts Provides Flexibility

**Model Performance:**
- **Training:** Exact fit to 5 calibration points
- **Testing:** < 5% average error on out-of-sample data

**Example Results:**
| Days | Market | Model | Error |
|------|--------|-------|-------|
| 4    | $8.60  | ~$9.00 | ~5%   |
| 6    | $11.10 | ~$11.50| ~4%   |
| 25   | $24.40 | ~$24.80| ~2%   |

**Show the plot:**
- `python real_data.py` generates calibration visualization
- Blue dots = training, red dots = test, green line = model
- "You can see the model interpolates smoothly and predicts well"

### Key Finding 3: Piecewise Functions Work

**Tested configurations:**
```python
# Uniform curvature
c_list = [1, 1, 1, 1, 1, 1]  # Baseline

# Fat tails (for modeling crashes)
c_list = [1/2, 1, 1, 1, 1, 1/2]  # Flatter tails = higher probability

# Concentrated center
c_list = [1, 1, 4, 4, 1, 1]  # Steeper center = more ATM focus
```

**Trade-off:**
- "More parameters → better fit but risk overfitting"
- "I used 6 parameters for 5 training points - parsimonious"

---

## Technical Deep-Dive Questions

### Q: "How does Carr-Pelts pricing work mathematically?"

**Answer:**
"The pricing formula is:
```
C = e^(-rT) · [F·ω(z + τ(T)) - K·ω(z)]
```

where:
1. **z** solves a nonlinear equation: h(z + τ(T)) - h(z) = ln(F/K)
   - I use `scipy.optimize.root_scalar` for this
2. **ω(z)** is the integral of exp(-h(x)) from -∞ to z
   - I use `scipy.integrate.quad` for numerical integration
3. **τ(T)** comes from market implied volatilities
4. **h(x)** is constructed from piecewise quadratics

The key insight is that h(x) controls the **shape** of the return distribution, while τ(t) controls the **time evolution** of volatility."

**Code reference:** `carrpelts.py:37-55`

---

### Q: "How do you calibrate the model?"

**Answer:**
"Calibration happens in two steps:

**Step 1: Extract τ(t) from market data**
- Use Black-Scholes to get implied volatilities from option prices
- Feed these to `find_tau()` which builds the piecewise function
- Formula: τ²(T) = Σ σᵢ²·Δtᵢ

**Step 2: Choose h(x) parameters**
- Define nodes: [-∞, -2, -1, 0, 1, 2, +∞]
- Set curvature: c_list = [1, 1, 1, 1, 1, 1]
- `find_h()` builds the function ensuring:
  - Convexity (h'' > 0)
  - Smoothness (C¹ continuity)
  - Normalization (∫ exp(-h) dx = 1)

The model is then ready to price any (K, T) combination."

**Code reference:** `carrpelts.py:118-127`

---

### Q: "What was the hardest part of this project?"

**Good answers:**

1. **Mathematical:**
   - "Ensuring C¹ continuity in the piecewise h(x) construction"
   - "The coefficients propagate through the nodes - one mistake breaks everything"
   - `carrpelts.py:87-92` shows the recursion

2. **Numerical:**
   - "The normalization step requires integrating exp(-h(x)) over (-∞, +∞)"
   - "With piecewise functions, this means multiple numerical integrals"
   - "Had to ensure sufficient accuracy while avoiding numerical instability"

3. **Validation:**
   - "Proving Carr-Pelts reduces to Black-Scholes required careful choice of h(x)"
   - "Had to match h(x) = x²/2 + log(√2π) exactly"
   - "Small errors compound in the pricing formula"

---

## Quick Demo for Interviews

If you have 2-3 minutes to show code:

```python
# DEMO SCRIPT (run in Python interpreter)

# 1. Black-Scholes validation
from blackscholes import *
print("Black-Scholes Price:", black_scholes_call_price(0.5, 25, 32, 0.05, 0.3))
print("Implied Vol:", black_scholes_implied_volatility(0.5, 25, 32, 0.05, 7.9))

# 2. Data retrieval
from data.search import search_options
data = search_options(strike_price=2365)
print(f"\nRetrieved {len(data)} SPX options")
print(data[['expiration', 'strike', 'ask']].head())

# 3. Carr-Pelts model
from carrpelts import carr_pelts_model
import math
model = carr_pelts_model(
    2368.06, 2365, 0.0289,
    [1/365, 8/365, 14/365, 22/365, 29/365],
    [6.8, 13.1, 16.8, 21.5, 26.5],
    [-math.inf, -2, -1, 0, 1, 2, math.inf],
    0.5*math.log(2*math.pi), 1, [1]*6
)
print(f"\nModel prediction for 15 days: ${model(15/365, 2365):.2f}")

# 4. Visualization
import matplotlib.pyplot as plt
# ... (show the calibration plot from real_data.py)
```

---

## Closing Statement

**Wrap-up:**
"This project taught me how theoretical models break down in real markets, and how more sophisticated mathematical frameworks like Carr-Pelts can address those limitations. I gained experience in:
- Mathematical finance theory
- Numerical methods (root-finding, integration)
- Real market data analysis
- Python scientific computing (scipy, numpy, pandas)
- Model validation and testing

I'm excited to apply these skills to [role-specific context]."

---

## File Reference Quick Guide

| What to Show | File | Lines |
|--------------|------|-------|
| BS pricing formula | `blackscholes.py` | 5-24 |
| BS implied vol | `blackscholes.py` | 26-39 |
| τ(t) construction | `carrpelts.py` | 58-80 |
| h(x) piecewise building | `carrpelts.py` | 82-115 |
| Full model calibration | `carrpelts.py` | 118-127 |
| Data retrieval | `data/search.py` | 4-47 |
| Real data example | `real_data.py` | 8-37 |
| Mathematical tests | `tests_examples.py` | 5-50 |
| Full demo | `demo.py` | All |

---

## Additional Resources

- **Detailed Walkthrough:** `RESEARCH_WALKTHROUGH.md`
- **Project Overview:** `README.md`
- **Code Repository:** All `.py` files

Good luck with your interviews! 🚀
