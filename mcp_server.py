import os
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf
from pypfopt import EfficientFrontier, HRPOpt, expected_returns, risk_models
from pypfopt.discrete_allocation import DiscreteAllocation
from mcp.server.fastmcp import FastMCP
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
import uvicorn

# Disable strict localhost-only DNS rebinding protection so Render's *.onrender.com Host header is accepted
try:
    from mcp.server.transport_security import TransportSecuritySettings

    mcp = FastMCP(
        "PyPortfolioOpt",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )
except ImportError:
    mcp = FastMCP(
        "PyPortfolioOpt",
        stateless_http=True,
        json_response=True,
    )


def _fetch_prices(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Download adjusted close prices via yfinance and clean missing values."""
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    if len(clean_tickers) < 2:
        raise ValueError("At least 2 valid tickers are required for portfolio optimization.")

    raw = yf.download(
        clean_tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No historical price data returned for tickers: {clean_tickers}")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = clean_tickers

    prices = prices.dropna(axis=1, how="all")
    missing_tickers = set(clean_tickers) - set(prices.columns)
    if missing_tickers:
        raise ValueError(f"Failed to fetch price data for tickers: {sorted(missing_tickers)}")

    prices = prices.ffill().dropna()
    if len(prices) < 30:
        raise ValueError(f"Insufficient overlapping trading days ({len(prices)} days). Try a longer period.")

    return prices


def _compute_mu_and_cov(
    prices: pd.DataFrame,
    expected_returns_method: str = "mean_historical_return",
    risk_model_method: str = "ledoit_wolf",
) -> tuple[pd.Series, pd.DataFrame]:
    """Calculate expected returns vector and covariance matrix."""
    if expected_returns_method == "ema_historical_return":
        mu = expected_returns.ema_historical_return(prices)
    else:
        mu = expected_returns.mean_historical_return(prices)

    if risk_model_method == "sample_cov":
        S = risk_models.sample_cov(prices)
    elif risk_model_method == "exp_cov":
        S = risk_models.exp_cov(prices)
    else:
        S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()

    return mu, S


@mcp.tool()
def optimize_portfolio(
    tickers: list[str],
    period: str = "3y",
    objective: str = "max_sharpe",
    target_volatility: Optional[float] = None,
    target_return: Optional[float] = None,
    risk_free_rate: float = 0.04,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    expected_returns_method: str = "mean_historical_return",
    risk_model_method: str = "ledoit_wolf",
) -> dict:
    """
    Perform Mean-Variance Portfolio Optimization using PyPortfolioOpt.

    Args:
        tickers: List of ticker symbols (e.g., ["SCHG", "BRK-B", "IAUM"] or ["0050.TW", "2881.TW"]).
        period: Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".
        objective: Optimization objective: "max_sharpe", "min_volatility", "efficient_risk", or "efficient_return".
        target_volatility: Required if objective is "efficient_risk" (annualized volatility target, e.g., 0.15).
        target_return: Required if objective is "efficient_return" (annualized return target, e.g., 0.12).
        risk_free_rate: Annualized risk-free rate (default 0.04 for USD; use ~0.015 for TWD).
        min_weight: Minimum weight per asset (0.0 to 1.0).
        max_weight: Maximum weight per asset (0.0 to 1.0).
        expected_returns_method: "mean_historical_return" or "ema_historical_return".
        risk_model_method: "ledoit_wolf" (recommended), "sample_cov", or "exp_cov".
    """
    prices = _fetch_prices(tickers, period=period)
    mu, S = _compute_mu_and_cov(prices, expected_returns_method, risk_model_method)

    last_err = None
    for solver in ("CLARABEL", "OSQP", "SCS"):
        try:
            ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight), solver=solver)
            if objective == "min_volatility":
                ef.min_volatility()
            elif objective == "efficient_risk":
                if target_volatility is None:
                    raise ValueError("target_volatility must be specified when objective='efficient_risk'.")
                ef.efficient_risk(target_volatility=target_volatility)
            elif objective == "efficient_return":
                if target_return is None:
                    raise ValueError("target_return must be specified when objective='efficient_return'.")
                ef.efficient_return(target_return=target_return)
            else:
                ef.max_sharpe(risk_free_rate=risk_free_rate)

            cleaned_weights = ef.clean_weights()
            ret, vol, sharpe = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free_rate)
            return {
                "status": "success",
                "objective": objective,
                "solver_used": solver,
                "period": period,
                "data_points": len(prices),
                "date_range": {
                    "start": str(prices.index[0].date()),
                    "end": str(prices.index[-1].date()),
                },
                "weights": dict(cleaned_weights),
                "metrics": {
                    "expected_annual_return": round(float(ret), 6),
                    "annual_volatility": round(float(vol), 6),
                    "sharpe_ratio": round(float(sharpe), 4),
                    "risk_free_rate": risk_free_rate,
                },
                "asset_expected_returns": {k: round(float(v), 6) for k, v in mu.items()},
            }
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Optimization failed across all solvers: {last_err}")


@mcp.tool()
def optimize_hrp(
    tickers: list[str],
    period: str = "3y",
    risk_free_rate: float = 0.04,
) -> dict:
    """
    Perform Hierarchical Risk Parity (HRP) optimization using PyPortfolioOpt.
    Ideal when assets are highly correlated or out-of-sample robustness is prioritized.

    Args:
        tickers: List of ticker symbols (e.g., ["SCHG", "BRK-B", "IAUM"]).
        period: Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".
        risk_free_rate: Annualized risk-free rate (default 0.04).
    """
    prices = _fetch_prices(tickers, period=period)
    returns = prices.pct_change().dropna()

    hrp = HRPOpt(returns)
    hrp.optimize()
    cleaned_weights = hrp.clean_weights()
    ret, vol, sharpe = hrp.portfolio_performance(verbose=False, risk_free_rate=risk_free_rate)

    return {
        "status": "success",
        "method": "Hierarchical Risk Parity (HRP)",
        "period": period,
        "data_points": len(prices),
        "date_range": {
            "start": str(prices.index[0].date()),
            "end": str(prices.index[-1].date()),
        },
        "weights": dict(cleaned_weights),
        "metrics": {
            "expected_annual_return": round(float(ret), 6),
            "annual_volatility": round(float(vol), 6),
            "sharpe_ratio": round(float(sharpe), 4),
            "risk_free_rate": risk_free_rate,
        },
    }


@mcp.tool()
def calculate_discrete_allocation(
    weights: dict[str, float],
    total_portfolio_value: float,
    latest_prices: Optional[dict[str, float]] = None,
    lot_size: int = 1,
    current_holdings: Optional[dict[str, float]] = None,
) -> dict:
    """
    Convert target portfolio weights into integer share counts and leftover cash.
    Supports rebalancing delta calculation if current_holdings is provided.

    Args:
        weights: Dictionary mapping ticker symbol to target weight (e.g., {"SCHG": 0.55, "BRK-B": 0.35, "IAUM": 0.10}).
        total_portfolio_value: Total capital to allocate (including value of existing holdings if rebalancing).
        latest_prices: Optional dict of latest prices. If omitted, fetches latest closing prices via yfinance.
        lot_size: Minimum trading unit (1 for US stocks or Taiwan fractional shares; 1000 for Taiwan board lots).
        current_holdings: Optional dict of currently held shares (e.g., {"SCHG": 120, "BRK-B": 15}).
    """
    clean_weights = {k.strip().upper(): float(v) for k, v in weights.items() if float(v) > 0}
    tickers = list(clean_weights.keys())

    if latest_prices:
        price_map = {k.strip().upper(): float(v) for k, v in latest_prices.items()}
    else:
        raw = yf.download(tickers, period="5d", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw["Close"].ffill().iloc[-1]
            price_map = {t: float(close_df[t]) for t in tickers}
        else:
            price_map = {tickers[0]: float(raw["Close"].ffill().iloc[-1])}

    unit_prices = pd.Series({t: price_map[t] * lot_size for t in tickers})

    da = DiscreteAllocation(clean_weights, unit_prices, total_portfolio_value=total_portfolio_value)
    allocation_lots, leftover = da.lp_portfolio(solver="CLARABEL")

    target_shares = {t: int(allocation_lots.get(t, 0)) * lot_size for t in tickers}
    actual_values = {t: round(target_shares[t] * price_map[t], 2) for t in tickers}
    invested_total = sum(actual_values.values())
    actual_weights = {
        t: round(actual_values[t] / total_portfolio_value, 4) if total_portfolio_value > 0 else 0.0
        for t in tickers
    }

    rebalance_actions = None
    if current_holdings is not None:
        norm_holdings = {k.strip().upper(): float(v) for k, v in current_holdings.items()}
        all_symbols = sorted(set(tickers) | set(norm_holdings.keys()))
        rebalance_actions = {}
        for sym in all_symbols:
            cur = norm_holdings.get(sym, 0.0)
            tgt = float(target_shares.get(sym, 0))
            diff = tgt - cur
            rebalance_actions[sym] = {
                "current_shares": cur,
                "target_shares": tgt,
                "delta_shares": diff,
                "action": "BUY" if diff > 0 else ("SELL" if diff < 0 else "HOLD"),
            }

    return {
        "status": "success",
        "lot_size": lot_size,
        "latest_prices": {t: round(price_map[t], 4) for t in tickers},
        "target_shares": target_shares,
        "allocated_values": actual_values,
        "actual_weights": actual_weights,
        "total_invested": round(invested_total, 2),
        "leftover_cash": round(float(leftover), 2),
        "rebalance_actions": rebalance_actions,
    }


@mcp.tool()
def analyze_portfolio_metrics(
    weights: dict[str, float],
    period: str = "3y",
    risk_free_rate: float = 0.04,
) -> dict:
    """
    Evaluate historical performance, Sharpe ratio, max drawdown, and correlation matrix
    for a given fixed-weight portfolio.

    Args:
        weights: Dictionary mapping ticker symbol to portfolio weight (must sum to ~1.0).
        period: Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".
        risk_free_rate: Annualized risk-free rate (default 0.04).
    """
    clean_weights = {k.strip().upper(): float(v) for k, v in weights.items() if float(v) > 0}
    weight_sum = sum(clean_weights.values())
    if not np.isclose(weight_sum, 1.0, atol=0.02):
        raise ValueError(f"Weights must sum to 1.0 (got {weight_sum:.4f}).")

    norm_weights = {k: v / weight_sum for k, v in clean_weights.items()}
    tickers = list(norm_weights.keys())

    prices = _fetch_prices(tickers, period=period)
    daily_returns = prices[tickers].pct_change().dropna()

    w_vec = np.array([norm_weights[t] for t in tickers])
    port_daily_ret = daily_returns.values @ w_vec

    ann_return = float(np.mean(port_daily_ret) * 252)
    ann_vol = float(np.std(port_daily_ret, ddof=1) * np.sqrt(252))
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    cum_curve = np.cumprod(1.0 + port_daily_ret)
    running_max = np.maximum.accumulate(cum_curve)
    drawdowns = (cum_curve - running_max) / running_max
    max_drawdown = float(np.min(drawdowns))

    corr_matrix = daily_returns.corr().round(4).to_dict()

    return {
        "status": "success",
        "period": period,
        "date_range": {
            "start": str(prices.index[0].date()),
            "end": str(prices.index[-1].date()),
        },
        "normalized_weights": {k: round(v, 4) for k, v in norm_weights.items()},
        "metrics": {
            "annualized_return": round(ann_return, 6),
            "annualized_volatility": round(ann_vol, 6),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown": round(max_drawdown, 6),
            "risk_free_rate": risk_free_rate,
        },
        "correlation_matrix": corr_matrix,
    }


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    """Lightweight health endpoint for Render & external keep-alive pings."""
    return JSONResponse({"status": "ok", "service": "PyPortfolioOpt-MCP"})


class BearerAuthMiddleware:
    """Optional Bearer token guard for public Render URLs (preserves ASGI lifespan)."""

    def __init__(self, app, token: Optional[str]):
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.token:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path == "/health":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode("utf-8")
        expected = f"Bearer {self.token}"
        if auth_header != expected:
            res = JSONResponse({"error": "Unauthorized: Invalid or missing Bearer token"}, status_code=401)
            await res(scope, receive, send)
            return

        await self.app(scope, receive, send)


base_app = CORSMiddleware(
    mcp.streamable_http_app(),
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)

app = BearerAuthMiddleware(
    base_app,
    token=os.environ.get("MCP_AUTH_TOKEN"),
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
