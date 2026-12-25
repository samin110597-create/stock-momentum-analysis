"""Shared single-instrument momentum calculations for the terminal and hosted dashboard."""
import math


def indicators(df):
    df = df.sort_index().copy()
    if not df.index.is_unique:
        raise ValueError('Expected a single price per date')
    # Step 8: Calculate daily returns (percentage change from previous day)
    df['Daily Return'] = df['Close'].pct_change()

    # Step 9: Calculate MACD (Moving Average Convergence Divergence) and Signal Line
    short_ema = df['Close'].ewm(span=12, adjust=False).mean()
    long_ema = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = short_ema - long_ema
    df['Signal Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Step 10: Calculate Bollinger Bands (upper and lower bands for volatility)
    rolling_mean = df['Close'].rolling(window=20).mean()
    rolling_std = df['Close'].rolling(window=20).std()
    df['Upper Band'] = rolling_mean + (rolling_std * 2)
    df['Lower Band'] = rolling_mean - (rolling_std * 2)

    # Step 11: Calculate RSI (Relative Strength Index)
    delta = df['Close'].diff(1)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Step 12: Calculate Exponential Moving Average (EMA) for 50 and 200 periods
    df['50-day EMA'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['200-day EMA'] = df['Close'].ewm(span=200, adjust=False).mean()


    df['7-day MA'] = df.Close.rolling(7).mean()
    df['30-day MA'] = df.Close.rolling(30).mean()
    return df


def momentum(df):
    if len(df) < 50:
        return None
    x = indicators(df).iloc[-1]
    ma = x['7-day MA']/x['30-day MA']-1
    return {"macd":float(x.MACD), "rsi":float(x.RSI) if math.isfinite(x.RSI) else None,
            "ma7":float(x['7-day MA']), "ma30":float(x['30-day MA']),
            "momentum":float(math.tanh(ma/.03))}
