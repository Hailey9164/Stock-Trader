import numpy as np
import pandas as pd

rng = np.random.default_rng(4200)
SYMBOLS = ["KO", "JNJ", "CAT", "MSFT", "PG", "XOM", "VZ", "AAPL", "JPM", "WMT", "PFE", "HD"]
START_PX = {"KO": 55, "JNJ": 145, "CAT": 130, "MSFT": 100, "PG": 95, "XOM": 70, "VZ": 55,
            "AAPL": 40, "JPM": 100, "WMT": 95, "PFE": 35, "HD": 180}
dates = pd.bdate_range("2019-01-02", "2023-11-28")

prices = []
for s in SYMBOLS:
    drift = rng.normal(0.0003, 0.0002)
    vol = rng.uniform(0.008, 0.016)
    close = START_PX[s] * np.exp(np.cumsum(rng.normal(drift, vol, len(dates))))
    volume = (rng.lognormal(mean=15.5, sigma=0.35, size=len(dates))).astype(int)
    prices.append(pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Symbol": s,
                                "Close": close.round(2), "Volume": volume}))
pd.concat(prices, ignore_index=True).to_csv("sample_market_A.csv", index=False)

POS = ["{} raises full-year outlook", "{} beats quarterly earnings estimates", "{} announces dividend increase",
       "{} wins large new contract", "Analysts upgrade {} to buy", "{} launches well-received product"]
NEG = ["{} cuts full-year guidance", "{} misses quarterly earnings estimates", "{} faces new regulatory probe",
       "Analysts downgrade {} to sell", "{} recalls product after safety concerns", "Strike hits {} supplier"]
NEU = ["{} to present at industry conference", "{} names new chief financial officer",
       "{} schedules earnings call", "{} files routine annual report"]

news = []
for s in SYMBOLS:
    for d in dates[rng.random(len(dates)) < 0.06]:           # about one news day in 17
        for _ in range(rng.integers(1, 3)):
            pool = POS if (u := rng.random()) < 0.35 else NEG if u < 0.65 else NEU
            ts = d + pd.Timedelta(hours=int(rng.integers(6, 20)), minutes=int(rng.integers(0, 60)))
            news.append((ts.strftime("%Y-%m-%d %H:%M:%S"), s, pool[rng.integers(len(pool))].format(s)))
pd.DataFrame(news, columns=["Timestamp", "Symbol", "Headline"]).sort_values(["Timestamp", "Symbol"]) \
    .to_csv("sample_news.csv", index=False)
print("wrote sample_market_A.csv and sample_news.csv (MADE-UP stand-in data)")