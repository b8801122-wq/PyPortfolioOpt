import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import { z } from "zod";

export interface Env {}

const TRADING_DAYS = 252;

interface PriceSeries {
  dates: string[];
  closes: number[];
}

/** 從 Yahoo Finance v8 JSON API 抓取歷史收盤價 (支援美股與台股 .TW/.TWO) */
async function fetchYahooHistory(ticker: string, period: string): Promise<PriceSeries> {
  const rangeMap: Record<string, string> = {
    "1y": "1y",
    "2y": "2y",
    "3y": "3y",
    "5y": "5y",
    max: "max",
  };
  const range = rangeMap[period] ?? "3y";
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
    ticker.trim()
  )}?range=${range}&interval=1d&events=div,splits`;

  const res = await fetch(url, {
    headers: {
      "User-Agent": "Mozilla/5.0 (compatible; PyPortfolioOpt-MCP-CF/1.0)",
      Accept: "application/json",
    },
  });

  if (!res.ok) {
    throw new Error(`Yahoo Finance HTTP ${res.status} for ${ticker}`);
  }

  const json = (await res.json()) as {
    chart?: {
      result?: Array<{
        timestamp?: number[];
        indicators?: {
          adjclose?: Array<{ adjclose?: Array<number | null> }>;
          quote?: Array<{ close?: Array<number | null> }>;
        };
      }>;
      error?: { description?: string };
    };
  };

  const result = json.chart?.result?.[0];
  if (!result || !result.timestamp) {
    throw new Error(`No price data returned for ${ticker}: ${json.chart?.error?.description ?? "unknown"}`);
  }

  const adjCloses = result.indicators?.adjclose?.[0]?.adjclose;
  const rawCloses = result.indicators?.quote?.[0]?.close;
  const priceArr = adjCloses && adjCloses.length > 0 ? adjCloses : rawCloses;
  if (!priceArr) {
    throw new Error(`Missing close prices for ${ticker}`);
  }

  const dates: string[] = [];
  const closes: number[] = [];
  for (let i = 0; i < result.timestamp.length; i++) {
    const p = priceArr[i];
    if (p !== null && p !== undefined && Number.isFinite(p) && p > 0) {
      const d = new Date(result.timestamp[i] * 1000).toISOString().slice(0, 10);
      dates.push(d);
      closes.push(p);
    }
  }

  if (closes.length < 10) {
    throw new Error(`Insufficient historical data for ${ticker} (${closes.length} points)`);
  }

  return { dates, closes };
}

/** 抓取多檔標的並對齊共同交易日日報酬矩陣 (T x N) */
async function fetchAlignedReturns(
  tickers: string[],
  period: string
): Promise<{
  tickers: string[];
  returns: number[][]; // T x N
  latestPrices: Record<string, number>;
  alignedPrices: number[][]; // (T+1) x N
}> {
  const seriesList = await Promise.all(tickers.map((t) => fetchYahooHistory(t, period)));
  const latestPrices: Record<string, number> = {};
  tickers.forEach((t, idx) => {
    const c = seriesList[idx].closes;
    latestPrices[t] = Number(c[c.length - 1].toFixed(4));
  });

  // 建立日期映射並取交集
  const maps = seriesList.map((s) => {
    const m = new Map<string, number>();
    s.dates.forEach((d, i) => m.set(d, s.closes[i]));
    return m;
  });

  const commonDates = seriesList[0].dates.filter((d) => maps.every((m) => m.has(d)));
  if (commonDates.length < 10) {
    throw new Error(`Insufficient overlapping trading days across tickers (${commonDates.length} days)`);
  }

  const alignedPrices: number[][] = commonDates.map((d) => maps.map((m) => m.get(d)!));
  const returns: number[][] = [];
  for (let t = 1; t < alignedPrices.length; t++) {
    const row: number[] = [];
    for (let i = 0; i < tickers.length; i++) {
      row.push(alignedPrices[t][i] / alignedPrices[t - 1][i] - 1);
    }
    returns.push(row);
  }

  return { tickers, returns, latestPrices, alignedPrices };
}

/** 計算年化預期報酬率 (Mean 或 EMA) */
function computeExpectedReturns(
  returns: number[][],
  method: "mean_historical_return" | "ema_historical_return" = "mean_historical_return",
  span = 500
): number[] {
  const T = returns.length;
  const N = returns[0].length;
  const mu = new Array(N).fill(0);

  if (method === "ema_historical_return") {
    const alpha = 2 / (span + 1);
    for (let i = 0; i < N; i++) {
      let ema = returns[0][i];
      for (let t = 1; t < T; t++) {
        ema = alpha * returns[t][i] + (1 - alpha) * ema;
      }
      mu[i] = ema * TRADING_DAYS;
    }
  } else {
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let t = 0; t < T; t++) sum += returns[t][i];
      mu[i] = (sum / T) * TRADING_DAYS;
    }
  }
  return mu;
}

/** 計算年化共變異數矩陣 (Sample / Exp / Ledoit-Wolf Shrinkage) */
function computeCovariance(
  returns: number[][],
  method: "ledoit_wolf" | "sample_cov" | "exp_cov" = "ledoit_wolf",
  span = 180
): number[][] {
  const T = returns.length;
  const N = returns[0].length;
  const means = new Array(N).fill(0);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let t = 0; t < T; t++) s += returns[t][i];
    means[i] = s / T;
  }

  const cov: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));

  if (method === "exp_cov") {
    const alpha = 2 / (span + 1);
    let weightSum = 0;
    const weights = new Array(T).fill(0);
    for (let t = 0; t < T; t++) {
      weights[t] = Math.pow(1 - alpha, T - 1 - t);
      weightSum += weights[t];
    }
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let s = 0;
        for (let t = 0; t < T; t++) {
          s += weights[t] * (returns[t][i] - means[i]) * (returns[t][j] - means[j]);
        }
        const val = (s / weightSum) * TRADING_DAYS;
        cov[i][j] = val;
        cov[j][i] = val;
      }
    }
    return cov;
  }

  // Sample covariance (daily)
  const dailyCov: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));
  for (let i = 0; i < N; i++) {
    for (let j = i; j < N; j++) {
      let s = 0;
      for (let t = 0; t < T; t++) {
        s += (returns[t][i] - means[i]) * (returns[t][j] - means[j]);
      }
      const val = s / (T - 1);
      dailyCov[i][j] = val;
      dailyCov[j][i] = val;
    }
  }

  if (method === "sample_cov") {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) cov[i][j] = dailyCov[i][j] * TRADING_DAYS;
    }
    return cov;
  }

  // Ledoit-Wolf constant-variance shrinkage (Oracle Approximating / analytical shrinkage)
  let trace = 0;
  let frobSq = 0;
  for (let i = 0; i < N; i++) {
    trace += dailyCov[i][i];
    for (let j = 0; j < N; j++) {
      frobSq += dailyCov[i][j] * dailyCov[i][j];
    }
  }
  const muTarget = trace / N;
  let deltaSq = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const targetVal = i === j ? muTarget : 0;
      const diff = dailyCov[i][j] - targetVal;
      deltaSq += diff * diff;
    }
  }

  let betaBarSq = 0;
  for (let t = 0; t < T; t++) {
    let normSq = 0;
    for (let i = 0; i < N; i++) {
      const di = returns[t][i] - means[i];
      for (let j = 0; j < N; j++) {
        const dj = returns[t][j] - means[j];
        const diff = di * dj - dailyCov[i][j];
        normSq += diff * diff;
      }
    }
    betaBarSq += normSq;
  }
  betaBarSq /= T * T;

  const shrinkage = deltaSq > 0 ? Math.max(0, Math.min(1, betaBarSq / deltaSq)) : 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const targetVal = i === j ? muTarget : 0;
      cov[i][j] = ((1 - shrinkage) * dailyCov[i][j] + shrinkage * targetVal) * TRADING_DAYS;
    }
  }
  return cov;
}

/** 將權重向量投影至帶上下限的單純形 (sum(w)=1, minW <= w_i <= maxW) */
function projectSimplexBox(v: number[], minW: number, maxW: number): number[] {
  const n = v.length;
  const effMin = Math.min(minW, 1 / n);
  const effMax = Math.max(maxW, 1 / n);

  let lo = Math.min(...v) - effMax;
  let hi = Math.max(...v) - effMin;

  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (lo + hi);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += Math.max(effMin, Math.min(effMax, v[i] - mid));
    }
    if (sum > 1) lo = mid;
    else hi = mid;
  }

  const lambda = 0.5 * (lo + hi);
  const w = v.map((val) => Math.max(effMin, Math.min(effMax, val - lambda)));
  const total = w.reduce((a, b) => a + b, 0);
  return w.map((val) => val / total);
}

function matVecMul(M: number[][], v: number[]): number[] {
  return M.map((row) => row.reduce((acc, val, j) => acc + val * v[j], 0));
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** 均值-變異數投資組合最佳化 (Projected Gradient Ascent/Descent) */
function solveMeanVariance(
  mu: number[],
  cov: number[][],
  objective: "max_sharpe" | "min_volatility" | "efficient_risk" | "efficient_return",
  rf: number,
  minW: number,
  maxW: number,
  targetVolatility?: number | null,
  targetReturn?: number | null
): number[] {
  const n = mu.length;
  let w = projectSimplexBox(new Array(n).fill(1 / n), minW, maxW);

  const evalObjAndGrad = (weights: number[]): { val: number; grad: number[] } => {
    const ret = dot(mu, weights);
    const sigW = matVecMul(cov, weights);
    const variance = Math.max(1e-10, dot(weights, sigW));
    const vol = Math.sqrt(variance);

    if (objective === "min_volatility") {
      // Minimize variance -> maximize -0.5 * w^T Sigma w
      return {
        val: -0.5 * variance,
        grad: sigW.map((x) => -x),
      };
    }

    if (objective === "efficient_risk") {
      const tVol = targetVolatility ?? 0.15;
      const penalty = 50.0;
      const excess = Math.max(0, vol - tVol);
      const val = ret - penalty * excess * excess;
      const grad = mu.map((m, i) => m - (excess > 0 ? 2 * penalty * excess * (sigW[i] / vol) : 0));
      return { val, grad };
    }

    if (objective === "efficient_return") {
      const tRet = targetReturn ?? 0.12;
      const penalty = 50.0;
      const shortfall = Math.max(0, tRet - ret);
      const val = -0.5 * variance - penalty * shortfall * shortfall;
      const grad = sigW.map((sw, i) => -sw + (shortfall > 0 ? 2 * penalty * shortfall * mu[i] : 0));
      return { val, grad };
    }

    // max_sharpe: maximize (ret - rf) / vol
    const excessRet = ret - rf;
    const sharpe = excessRet / vol;
    const grad = mu.map((m, i) => (m * vol - excessRet * (sigW[i] / vol)) / variance);
    return { val: sharpe, grad };
  };

  let stepSize = 0.05;
  let { val: curVal, grad } = evalObjAndGrad(w);

  for (let iter = 0; iter < 800; iter++) {
    const candidate = projectSimplexBox(
      w.map((wi, i) => wi + stepSize * grad[i]),
      minW,
      maxW
    );
    const nextEval = evalObjAndGrad(candidate);
    if (nextEval.val >= curVal - 1e-12) {
      const diff = Math.max(...candidate.map((c, i) => Math.abs(c - w[i])));
      w = candidate;
      curVal = nextEval.val;
      grad = nextEval.grad;
      stepSize = Math.min(0.2, stepSize * 1.05);
      if (diff < 1e-8 && iter > 50) break;
    } else {
      stepSize *= 0.5;
      if (stepSize < 1e-9) break;
    }
  }

  return w;
}

/** 層級風險平價演算法 (Hierarchical Risk Parity - López de Prado) */
function solveHRP(cov: number[][]): number[] {
  const n = cov.length;
  if (n === 1) return [1];

  // 1. Correlation & Distance matrix
  const std = cov.map((row, i) => Math.sqrt(Math.max(1e-12, row[i])));
  const dist: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const corr = Math.max(-1, Math.min(1, cov[i][j] / (std[i] * std[j])));
      dist[i][j] = Math.sqrt(Math.max(0, 0.5 * (1 - corr)));
    }
  }

  // 2. Single-linkage agglomerative clustering
  interface ClusterNode {
    id: number;
    left?: ClusterNode;
    right?: ClusterNode;
    items: number[];
  }
  let clusters: ClusterNode[] = Array.from({ length: n }, (_, i) => ({ id: i, items: [i] }));
  let nextId = n;

  while (clusters.length > 1) {
    let bestI = 0;
    let bestJ = 1;
    let bestDist = Infinity;
    for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        let minD = Infinity;
        for (const a of clusters[i].items) {
          for (const b of clusters[j].items) {
            if (dist[a][b] < minD) minD = dist[a][b];
          }
        }
        if (minD < bestDist) {
          bestDist = minD;
          bestI = i;
          bestJ = j;
        }
      }
    }
    const merged: ClusterNode = {
      id: nextId++,
      left: clusters[bestI],
      right: clusters[bestJ],
      items: [...clusters[bestI].items, ...clusters[bestJ].items],
    };
    clusters = clusters.filter((_, idx) => idx !== bestI && idx !== bestJ);
    clusters.push(merged);
  }

  // 3. Quasi-diagonalization (leaf order)
  const sortIx = clusters[0].items;

  // 4. Recursive bisection
  const weights = new Array(n).fill(1);
  const getClusterVar = (indices: number[]): number => {
    const invVars = indices.map((idx) => 1 / Math.max(1e-12, cov[idx][idx]));
    const sumInv = invVars.reduce((a, b) => a + b, 0);
    const wSub = invVars.map((v) => v / sumInv);
    let v = 0;
    for (let a = 0; a < indices.length; a++) {
      for (let b = 0; b < indices.length; b++) {
        v += wSub[a] * wSub[b] * cov[indices[a]][indices[b]];
      }
    }
    return Math.max(1e-12, v);
  };

  let queue: number[][] = [sortIx];
  while (queue.length > 0) {
    const nextQueue: number[][] = [];
    for (const sub of queue) {
      if (sub.length <= 1) continue;
      const mid = Math.floor(sub.length / 2);
      const left = sub.slice(0, mid);
      const right = sub.slice(mid);
      const vLeft = getClusterVar(left);
      const vRight = getClusterVar(right);
      const alpha = 1 - vLeft / (vLeft + vRight);
      for (const idx of left) weights[idx] *= alpha;
      for (const idx of right) weights[idx] *= 1 - alpha;
      if (left.length > 1) nextQueue.push(left);
      if (right.length > 1) nextQueue.push(right);
    }
    queue = nextQueue;
  }

  const totalW = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / totalW);
}

/** 計算投組績效與相關係數矩陣 */
function evaluateMetrics(
  tickers: string[],
  weights: number[],
  mu: number[],
  cov: number[][],
  returns: number[][],
  rf: number
) {
  const expectedReturn = dot(mu, weights);
  const variance = Math.max(0, dot(weights, matVecMul(cov, weights)));
  const volatility = Math.sqrt(variance);
  const sharpeRatio = volatility > 0 ? (expectedReturn - rf) / volatility : 0;

  // Historical Max Drawdown
  let peak = 1;
  let wealth = 1;
  let maxDrawdown = 0;
  for (let t = 0; t < returns.length; t++) {
    let portRet = 0;
    for (let i = 0; i < tickers.length; i++) {
      portRet += weights[i] * returns[t][i];
    }
    wealth *= 1 + portRet;
    if (wealth > peak) peak = wealth;
    const dd = (wealth - peak) / peak;
    if (dd < maxDrawdown) maxDrawdown = dd;
  }

  // Correlation matrix
  const corrMatrix: Record<string, Record<string, number>> = {};
  for (let i = 0; i < tickers.length; i++) {
    corrMatrix[tickers[i]] = {};
    for (let j = 0; j < tickers.length; j++) {
      const denom = Math.sqrt(Math.max(1e-12, cov[i][i] * cov[j][j]));
      corrMatrix[tickers[i]][tickers[j]] = Number((cov[i][j] / denom).toFixed(4));
    }
  }

  const weightMap: Record<string, number> = {};
  tickers.forEach((t, i) => {
    weightMap[t] = Number(weights[i].toFixed(4));
  });

  return {
    weights: weightMap,
    performance: {
      expected_annual_return_pct: Number((expectedReturn * 100).toFixed(2)),
      annual_volatility_pct: Number((volatility * 100).toFixed(2)),
      sharpe_ratio: Number(sharpeRatio.toFixed(4)),
      max_drawdown_pct: Number((maxDrawdown * 100).toFixed(2)),
      risk_free_rate_pct: Number((rf * 100).toFixed(2)),
    },
    correlation_matrix: corrMatrix,
  };
}

/** 建立並註冊 4 個 PyPortfolioOpt MCP 工具 */
function createPortfolioMcpServer(): McpServer {
  const server = new McpServer({
    name: "PyPortfolioOpt",
    version: "1.0.0",
  });

  // 1. 均值-變異數投資組合最佳化
  server.tool(
    "optimize_portfolio",
    "Perform Mean-Variance Portfolio Optimization (max_sharpe, min_volatility, efficient_risk, efficient_return).",
    {
      tickers: z.array(z.string()).min(1).describe('List of ticker symbols (e.g., ["SCHG", "BRK-B", "IAUM"] or ["0050.TW", "2881.TW"]).'),
      period: z.string().default("3y").describe('Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".'),
      objective: z
        .enum(["max_sharpe", "min_volatility", "efficient_risk", "efficient_return"])
        .default("max_sharpe")
        .describe('Optimization objective: "max_sharpe", "min_volatility", "efficient_risk", or "efficient_return".'),
      target_volatility: z.number().nullable().optional().describe('Required if objective is "efficient_risk" (e.g., 0.15).'),
      target_return: z.number().nullable().optional().describe('Required if objective is "efficient_return" (e.g., 0.12).'),
      risk_free_rate: z.number().default(0.04).describe("Annualized risk-free rate (default 0.04 for USD; ~0.015 for TWD)."),
      min_weight: z.number().default(0).describe("Minimum weight per asset (0.0 to 1.0)."),
      max_weight: z.number().default(1).describe("Maximum weight per asset (0.0 to 1.0)."),
      expected_returns_method: z
        .enum(["mean_historical_return", "ema_historical_return"])
        .default("mean_historical_return"),
      risk_model_method: z.enum(["ledoit_wolf", "sample_cov", "exp_cov"]).default("ledoit_wolf"),
    },
    async ({
      tickers,
      period,
      objective,
      target_volatility,
      target_return,
      risk_free_rate,
      min_weight,
      max_weight,
      expected_returns_method,
      risk_model_method,
    }) => {
      const { returns, latestPrices } = await fetchAlignedReturns(tickers, period);
      const mu = computeExpectedReturns(returns, expected_returns_method);
      const cov = computeCovariance(returns, risk_model_method);
      const weights = solveMeanVariance(
        mu,
        cov,
        objective,
        risk_free_rate,
        min_weight,
        max_weight,
        target_volatility,
        target_return
      );
      const metrics = evaluateMetrics(tickers, weights, mu, cov, returns, risk_free_rate);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                objective,
                period,
                trading_days_analyzed: returns.length,
                latest_prices: latestPrices,
                ...metrics,
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  // 2. 層級風險平價最佳化 (HRP)
  server.tool(
    "optimize_hrp",
    "Perform Hierarchical Risk Parity (HRP) optimization for out-of-sample robustness.",
    {
      tickers: z.array(z.string()).min(1).describe('List of ticker symbols (e.g., ["SCHG", "BRK-B", "IAUM"]).'),
      period: z.string().default("3y").describe('Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".'),
      risk_free_rate: z.number().default(0.04).describe("Annualized risk-free rate (default 0.04)."),
    },
    async ({ tickers, period, risk_free_rate }) => {
      const { returns, latestPrices } = await fetchAlignedReturns(tickers, period);
      const mu = computeExpectedReturns(returns, "mean_historical_return");
      const cov = computeCovariance(returns, "sample_cov");
      const weights = solveHRP(cov);
      const metrics = evaluateMetrics(tickers, weights, mu, cov, returns, risk_free_rate);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                method: "HRP",
                period,
                trading_days_analyzed: returns.length,
                latest_prices: latestPrices,
                ...metrics,
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  // 3. 離散股數配置與再平衡計算
  server.tool(
    "calculate_discrete_allocation",
    "Convert target portfolio weights into integer share counts and leftover cash, supporting rebalancing deltas.",
    {
      weights: z.record(z.string(), z.number()).describe('Dictionary mapping ticker to target weight (e.g., {"SCHG": 0.55, "BRK-B": 0.35, "IAUM": 0.10}).'),
      total_portfolio_value: z.number().positive().describe("Total capital to allocate (including existing holdings value if rebalancing)."),
      latest_prices: z.record(z.string(), z.number()).nullable().optional().describe("Optional dict of latest prices; fetched automatically if omitted."),
      lot_size: z.number().int().positive().default(1).describe("Minimum trading unit (1 for US stocks / TW fractional; 1000 for TW board lots)."),
      current_holdings: z.record(z.string(), z.number()).nullable().optional().describe('Optional dict of currently held shares (e.g., {"SCHG": 120, "BRK-B": 15}).'),
    },
    async ({ weights, total_portfolio_value, latest_prices, lot_size, current_holdings }) => {
      const tickers = Object.keys(weights);
      const prices: Record<string, number> = { ...(latest_prices ?? {}) };

      // 補齊未提供的最新收盤價
      const missingTickers = tickers.filter((t) => prices[t] === undefined || prices[t] <= 0);
      if (missingTickers.length > 0) {
        const fetched = await Promise.all(missingTickers.map((t) => fetchYahooHistory(t, "1y")));
        missingTickers.forEach((t, i) => {
          const arr = fetched[i].closes;
          prices[t] = Number(arr[arr.length - 1].toFixed(4));
        });
      }

      // 依目標金額向下取整至 lot_size 倍數，再用貪婪演算法把剩餘現金配置給偏離目標最多的標的
      const allocation: Record<string, number> = {};
      let spent = 0;

      for (const t of tickers) {
        const targetDollar = total_portfolio_value * (weights[t] ?? 0);
        const lotCost = prices[t] * lot_size;
        const lots = lotCost > 0 ? Math.floor(targetDollar / lotCost) : 0;
        allocation[t] = lots * lot_size;
        spent += allocation[t] * prices[t];
      }

      let remaining = total_portfolio_value - spent;

      // 貪婪補買殘餘零頭資金
      while (true) {
        let bestTicker: string | null = null;
        let maxDeficit = -Infinity;

        for (const t of tickers) {
          const lotCost = prices[t] * lot_size;
          if (lotCost > 0 && lotCost <= remaining) {
            const curVal = allocation[t] * prices[t];
            const targetVal = total_portfolio_value * (weights[t] ?? 0);
            const deficit = targetVal - curVal;
            if (deficit > maxDeficit) {
              maxDeficit = deficit;
              bestTicker = t;
            }
          }
        }

        if (!bestTicker) break;
        allocation[bestTicker] += lot_size;
        remaining -= prices[bestTicker] * lot_size;
      }

      const tradeDelta: Record<string, number> = {};
      if (current_holdings) {
        for (const t of tickers) {
          tradeDelta[t] = allocation[t] - (current_holdings[t] ?? 0);
        }
      }

      const actualWeights: Record<string, number> = {};
      const allocatedTotal = total_portfolio_value - remaining;
      for (const t of tickers) {
        actualWeights[t] =
          allocatedTotal > 0 ? Number(((allocation[t] * prices[t]) / total_portfolio_value).toFixed(4)) : 0;
      }

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                total_portfolio_value,
                lot_size,
                latest_prices: prices,
                target_weights: weights,
                actual_weights: actualWeights,
                allocation_shares: allocation,
                ...(current_holdings ? { trade_delta_shares: tradeDelta } : {}),
                leftover_cash: Number(remaining.toFixed(2)),
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  // 4. 固定權重投資組合績效與相關性評估
  server.tool(
    "analyze_portfolio_metrics",
    "Evaluate historical performance, Sharpe ratio, max drawdown, and correlation matrix for a fixed-weight portfolio.",
    {
      weights: z.record(z.string(), z.number()).describe("Dictionary mapping ticker symbol to portfolio weight (must sum to ~1.0)."),
      period: z.string().default("3y").describe('Historical lookback window ("1y", "2y", "3y", "5y", "max"). Default "3y".'),
      risk_free_rate: z.number().default(0.04).describe("Annualized risk-free rate (default 0.04)."),
    },
    async ({ weights, period, risk_free_rate }) => {
      const tickers = Object.keys(weights);
      const rawWeights = tickers.map((t) => weights[t]);
      const sumW = rawWeights.reduce((a, b) => a + b, 0);
      const normWeights = sumW > 0 ? rawWeights.map((w) => w / sumW) : rawWeights;

      const { returns, latestPrices } = await fetchAlignedReturns(tickers, period);
      const mu = computeExpectedReturns(returns, "mean_historical_return");
      const cov = computeCovariance(returns, "ledoit_wolf");
      const metrics = evaluateMetrics(tickers, normWeights, mu, cov, returns, risk_free_rate);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                period,
                trading_days_analyzed: returns.length,
                latest_prices: latestPrices,
                ...metrics,
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  return server;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, mcp-session-id, mcp-protocol-version",
  "Access-Control-Expose-Headers": "mcp-session-id",
};

function withCors(response: Response): Response {
  const newHeaders = new Headers(response.headers);
  for (const [k, v] of Object.entries(CORS_HEADERS)) {
    newHeaders.set(k, v);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers: newHeaders,
  });
}

export default {
  async fetch(request: Request, _env: Env): Promise<Response> {
    const url = new URL(request.url);

    // 處理 CORS 預檢請求
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    // 健康檢查端點
    if (url.pathname === "/healthz" || url.pathname === "/") {
      return withCors(
        new Response(
          JSON.stringify({
            status: "ok",
            service: "pyportfolioopt-mcp-cf",
            endpoint: "/mcp",
          }),
          { headers: { "Content-Type": "application/json" } }
        )
      );
    }

    // MCP Streamable HTTP 端點（無狀態模式，確保多節點不掉線）
    if (url.pathname === "/mcp") {
      const server = createPortfolioMcpServer();
      const transport = new WebStandardStreamableHTTPServerTransport({
        sessionIdGenerator: undefined,
      });

      await server.connect(transport);
      const response = await transport.handleRequest(request);
      return withCors(response);
    }

    return withCors(new Response("Not Found", { status: 404 }));
  },
};
