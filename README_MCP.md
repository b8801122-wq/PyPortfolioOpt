# PyPortfolioOpt Streamable HTTP MCP Server

為 `b8801122-wq/PyPortfolioOpt` 打造的標準 **Streamable HTTP MCP Server**，專為 Gemini 自訂連接器與 Render 雲端部署設計。

## 內建 4 大量化投資工具

1. **`optimize_portfolio`**：效率前緣最佳化（支援 `max_sharpe`、`min_volatility`、`efficient_risk`、`efficient_return` 與 Ledoit-Wolf 共變異數收縮）。
2. **`optimize_hrp`**：階層風險平價（Hierarchical Risk Parity，適合高波動與高相關市場的穩健配置）。
3. **`calculate_discrete_allocation`**：離散股數與再平衡試算（支援美股整股 / 台股零股 `lot_size=1` 或台股整張 `lot_size=1000`，並可代入 `current_holdings` 自動算出 `BUY / SELL / HOLD` 股數）。
4. **`analyze_portfolio_metrics`**：評估既有固定權重組合（如 `55% SCHG + 35% BRK-B + 10% IAUM`）的年化報酬、波動率、夏普比率、最大回撤（Max Drawdown）與相關性矩陣。

## 部署至 Render 步驟

1. 將本壓縮檔內的 4 個檔案（`mcp_server.py`、`requirements.txt`、`render.yaml`、`README_MCP.md`）放入你的 GitHub 儲存庫 `b8801122-wq/PyPortfolioOpt` 根目錄並 Push。
2. 前往 [Render Dashboard](https://dashboard.render.com/)，點擊 **New +** $ightarrow$ **Blueprint**（或 **Web Service**），連結 `b8801122-wq/PyPortfolioOpt`。
3. Render 會自動讀取 `render.yaml` 並完成建置（強制使用預編譯 Binary Wheel 避免 Free Tier 512MB RAM 編譯逾時）。
4. 部署完成後，在 Render 服務頁面的 **Environment** 分頁可查看自動產生的 `MCP_AUTH_TOKEN`（若暫不需要驗證可將該環境變數刪除）。
5. 取得公開的 MCP Server 端點位址：
   `https://<你的服務名稱>.onrender.com/mcp`

## 防休眠設定（Render Free Tier 專用）

Render 免費方案在無流量 15 分鐘後會進入休眠。建議在 [cron-job.org](https://cron-job.org/) 建立免費排程，每 **10 分鐘**對以下網址發送一次 `GET` 請求即可保持 24 小時熱啟動：
`https://<你的服務名稱>.onrender.com/health`
