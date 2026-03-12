import numpy as np
import yfinance as yf
from scipy.stats import norm
import matplotlib.pyplot as plt


    

class MonteCarloPricer:
    def __init__(self, ticker, strike, expiry_years, risk_free_rate=0.045):
        self.ticker = ticker
        self.K = strike
        self.T = expiry_years
        self.r = risk_free_rate
        self.S0, self.sigma = self._fetch_market_data()

    def _fetch_market_data(self):
        data = yf.download(self.ticker, period="1y", interval="1d", progress=False)
        if data.empty:
            raise ValueError(f"Could not fetch data for ticker: {self.ticker}")
            
        # FIX: Access the value at the last position and convert to a float
        # .iloc[-1] gets the last row, .item() extracts the single number
        s0 = data['Close'].iloc[-1].item() 
        
        # Calculate log returns
        log_returns = np.log(data['Close'] / data['Close'].shift(1))
        
        sigma_val = log_returns.std().iloc[0]
        sigma = float(sigma_val * np.sqrt(252))        
        
        return s0, sigma

    def black_scholes_price(self):
        d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        
        call_price = (self.S0 * norm.cdf(d1)) - (self.K * np.exp(-self.r * self.T) * norm.cdf(d2))
        return call_price

    def simulate_paths(self, iterations=100000, antithetic=True):
        if antithetic:
            Z_half = np.random.standard_normal(iterations // 2)
            Z = np.concatenate([Z_half, -Z_half])
        else:
            Z = np.random.standard_normal(iterations)
            
        ST = self.S0 * np.exp((self.r - 0.5 * self.sigma**2) * self.T + 
                             self.sigma * np.sqrt(self.T) * Z)
        return ST

    def price_call_mc(self, iterations=100000):
        ST = self.simulate_paths(iterations)
        payoffs = np.maximum(ST - self.K, 0)
        price = np.exp(-self.r * self.T) * np.mean(payoffs)
        std_error = np.std(payoffs) / np.sqrt(iterations)
        return price, std_error

    def calculate_delta(self, h=0.01):
        # Price at current S0
        price_base, _ = self.price_call_mc(iterations=100000)
        
        # Price if stock goes up by h
        orig_s0 = self.S0
        self.S0 += h
        price_up, _ = self.price_call_mc(iterations=100000)
        
        # Reset S0
        self.S0 = orig_s0
        
        delta = (price_up - price_base) / h
        return delta

    def plot_paths(self, iterations=100):
        days = 252 * self.T
        dt = self.T / days
      
        price_paths = np.zeros((days, iterations))
        price_paths[0] = self.S0
        
        for t in range(1, days):
            Z = np.random.standard_normal(iterations)
            price_paths[t] = price_paths[t-1] * np.exp((self.r - 0.5 * self.sigma**2) * dt + 
                                                        self.sigma * np.sqrt(dt) * Z)
        
        plt.figure(figsize=(10,6))
        plt.plot(price_paths)
        plt.title(f"Monte Carlo Price Paths for {self.ticker}")
        plt.xlabel("Trading Days")
        plt.ylabel("Stock Price ($)")
        plt.grid(True)
        plt.show()

if __name__ == "__main__":

    pricer = MonteCarloPricer(ticker="AAPL", strike=240, expiry_years=1)
    
    bs_price = pricer.black_scholes_price()
    mc_price, se = pricer.price_call_mc(iterations=200000)
    
    print(rf"--- {pricer.ticker} Option Comparison ---")
    print(rf"Spot Price ($S_0$):     {pricer.S0:.2f}")
    print(rf"Annualized Vol ($\sigma$): {pricer.sigma:.2%}")
    print("-" * 35)
    print(rf"Black-Scholes Price:   ${bs_price:.4f}")
    print(rf"Monte Carlo Price:     ${mc_price:.4f}")
    print(rf"Standard Error:        {se:.4f}")
    print(rf"Price Difference:      {abs(bs_price - mc_price):.6f}")