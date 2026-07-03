# MT5 自動売買システム

## 概要

MetaTrader 5 (MT5) を使用したマルチ戦略自動売買システム。複数のアセットクラス（指数、貴金属、FX、エネルギー）を対象に、機械学習ベースのレジーム検出とテクニカル分析を組み合わせた戦略を実行します。

## システムアーキテクチャ

### 主要モジュール

- **main.py**: メインシステムクラス、全モジュールの統合
- **data_handler.py**: MT5データ取得・キャッシュ管理
- **mt5_execution.py**: 注文執行インターフェース
- **feature_engine.py**: テクニカル指標計算
- **hmm_module.py**: Gaussian HMMによる市場レジーム検出
- **strategy_engine.py**: 戦略エンジン＆グループスコアリング
- **erc_allocator.py**: ERC (Equal Risk Contribution) ポートフォリオ配分
- **anomaly_detection.py**: 異常検知・システム状態制御
- **risk_manager.py**: リスク管理機能
- **notification_manager.py**: 通知機能
- **error_handler.py**: エラーハンドリング
- **position_manager.py**: ポジション管理
- **entry_manager.py**: エントリー判断
- **system_controller.py**: システム制御
- **backtester.py**: バックテストエンジン

## 戦略

### アセットグループ

1. **Group1 (US & JP Indices)**: momentum_breakout
   - シンボル: #US30, #USSPX500, #USNDAQ100, #Japan225

2. **Group2 (EU Indices)**: hybrid
   - シンボル: #Germany40, #UK100

3. **Group3 (Metals)**: breakout_high_vol
   - シンボル: GOLD, SILVER

4. **Group4 (FX)**: mean_reversion
   - シンボル: EURUSD, GBPUSD, USDJPY

5. **Group5 (Energy)**: breakout
   - シンボル: WTI

### レジーム検出

Gaussian HMMを使用して市場を以下のレジームに分類：
- **TREND**: トレンド状態
- **RANGE**: レンジ状態
- **HIGH_VOL**: 高ボラティリティ状態

## リスク管理

### 実装済みのリスク管理機能

- **日次損失制限**: 1日の最大損失（残高の5%）
- **連続敗北制限**: 連続5敗で取引停止
- **ドローダウン制限**: 最大ドローダウン35%でシステム停止
- **ロット上限**: 絶対ロット上限0.10
- **マージンレベル監視**: マージンレベル500%以下で新規エントリー禁止
- **市場時間外フィルター**: 週末・祝日・閑散時間帯のエントリー禁止

## 設定

### 環境変数

主要な設定値は環境変数で上書き可能：

```bash
export MAX_POSITIONS=5
export MAX_RISK_PER_TRADE=0.001
export LOT_SAFETY_MAX=0.10
export MAX_DAILY_LOSS_PCT=0.05
export MAX_CONSECUTIVE_LOSSES=5
```

### config.py

詳細な設定は `config.py` を参照してください。

## インストール

```bash
pip install -r requirements.txt
```

## 実行方法

### ライブ取引

```bash
python main.py --login <MT5_LOGIN> --password <MT5_PASSWORD> --server <MT5_SERVER>
```

### フォワードテスト

```bash
python main.py --login <MT5_LOGIN> --password <MT5_PASSWORD> --server <MT5_SERVER> --forward
```

### バックテスト

```bash
python main.py --backtest
```

MT5履歴を使う場合：

```bash
python main.py --backtest --backtest-source mt5
```

バックテストは、M15を売買判断・ポジション更新に使用し、H1をHMMレジーム判定に使用します。
各M15時刻には、その時点で確定済みの直近H1バーだけを割り当てます。
H1はバックテスト期間に加えて、HMM学習用の最大500本を取得します。
`HMM_LOOKBACK_BARS`と`HMM_RETRAIN_DAYS`環境変数で、学習本数と再学習間隔を変更できます。
結果の`regime_audit`には、TREND・RANGE・HIGH_VOL別の損益、PF、決済理由、銘柄別成績が表示されます。

### バックテスト期間と取引コスト

`BACKTEST_BAR_OFFSET`は、直近から除外するM15バー数です。5000本ずつ
重複しない期間を比較する場合は、`0`、`5000`、`10000`を指定します。

`BACKTEST_COST_MULTIPLIER`は既定で`1.0`です。MT5履歴の各エントリーバーに
記録されたスプレッドを往復コストとして反映します。履歴スプレッドがゼロ
または欠損の場合は、MT5から取得した現在の銘柄スプレッドを代替値にします。
それも取得できない場合は`BACKTEST_MIN_SPREAD_POINTS`（既定`1.0` point）を
最低値として使用します。`audit.spread_symbol_fallback_applied_orders`と
`audit.spread_floor_applied_orders`、各`*_by_symbol`で補完回数を確認できます。
`BACKTEST_COST_MULTIPLIER`を`1.5`、`2.0`にするとストレステストできます。
任意のスリッページと往復手数料も設定できます。

```powershell
$env:BACKTEST_BAR_OFFSET="0"
$env:BACKTEST_COST_MULTIPLIER="1.0"
$env:BACKTEST_MIN_SPREAD_POINTS="1.0"
$env:BACKTEST_SLIPPAGE_POINTS_PER_SIDE="0"
$env:BACKTEST_COMMISSION_PER_LOT_ROUND_TURN="0"
py -3.13 main.py --backtest --backtest-source mt5
```

### Shutdown behavior

By default, `Ctrl+C` leaves managed positions open and prints a critical
warning with their tickets. Broker-side SL/TP remains active, but stealth TP
and cycle-managed exits stop until the system is restarted.

To attempt closing all managed positions when the process exits:

```powershell
$env:SHUTDOWN_CLOSE_POSITIONS="true"
```

Cooldown skip messages are rate-limited to once every 15 minutes by default:

```powershell
$env:COOLDOWN_LOG_INTERVAL_MINUTES="15"
```

### Symbol-regime selection audit

Save each offset result as JSON:

```powershell
$env:BACKTEST_BAR_OFFSET="0"
py -3.13 main.py --backtest --backtest-source mt5 `
  --backtest-report ".\logs\selection_offset0.json"
```

Repeat for offsets `5000` and `10000`, then compare all three:

```powershell
py -3.13 main.py --compare-backtest-reports `
  ".\logs\selection_offset0.json" `
  ".\logs\selection_offset5000.json" `
  ".\logs\selection_offset10000.json"
```

### Strict walk-forward validation

Walk-forward validation sorts JSON reports by their recorded data windows,
selects only `ADOPT` symbol-regime pairs from past reports, and evaluates those
pairs on the immediately following unseen report. Overlapping windows and
reports without `audit.data_window_start` / `audit.data_window_end` are
rejected.

Use at least four non-overlapping reports for a three-period training window
and one-period test window. More reports produce additional rolling folds.
Input order does not matter.

```powershell
$reports = @(
  ".\logs\selection_offset15000.json"
  ".\logs\selection_offset10000.json"
  ".\logs\selection_offset5000.json"
  ".\logs\selection_offset0.json"
)

py -3.13 main.py `
  --walk-forward-backtest-reports $reports `
  --walk-forward-train-periods 3 `
  --walk-forward-test-periods 1 `
  --walk-forward-report ".\logs\walk_forward.json"
```

`PASS` requires positive aggregate OOS PnL, the configured minimum profit
factor and trade count, and at least two thirds profitable deployed OOS
periods. `NO_SELECTION` means that the preceding training window selected no
`ADOPT` pair; it is not counted as a deployed OOS period. `INVALID_DATA`
means at least one input report used no transaction-cost multiplier, had no
minimum spread floor, or recorded trades with zero transaction cost. Regenerate
those reports with the current code before using the result for selection.

The final classifications are `ADOPT`, `CONDITIONAL`, `STOP`, and `HOLD`.
Defaults require at least 30 combined trades, profit factor 1.05, three
periods tested, positive combined PnL, and two profitable periods.

```powershell
$env:BACKTEST_SELECTION_MIN_TRADES="30"
$env:BACKTEST_SELECTION_MIN_PROFIT_FACTOR="1.05"
$env:BACKTEST_SELECTION_REQUIRED_PERIODS="3"
$env:BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS="2"
```

Run a backtest using only selected symbol-regime combinations:

```powershell
$env:BACKTEST_ALL_SYMBOLS_MODE="true"
$env:BACKTEST_UNRESTRICTED_REGIMES="true"
$env:BACKTEST_ALLOWED_SYMBOL_REGIMES="TREND:EURUSD,USDJPY;RANGE:GBPUSD;HIGH_VOL:GBPUSD"
```

This allowlist is used only by the backtester. An empty value disables it.

Each new JSON report also includes `trade_dimension_audit`. It breaks every
allowed symbol-regime pair down by:

- BUY / SELL direction
- UTC weekday
- UTC session (`00-07`, `08-15`, `16-23`)
- entry score band
- close reason

The same `--compare-backtest-reports` command combines these dimensions across
multiple periods. Reports created before this feature must be regenerated.

Backtest-only entry filters can validate one dimension at a time:

```powershell
$env:BACKTEST_ALLOWED_DIRECTIONS="SELL"
$env:BACKTEST_EXCLUDED_WEEKDAYS_UTC="TUESDAY"
$env:BACKTEST_ALLOWED_SESSIONS_UTC="EUROPE_08_15"
$env:BACKTEST_ENTRY_SCORE_MIN="0.75"
$env:BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE="2.0"
```

Use an empty string for categorical filters and `0` for score limits to
disable them. These settings are not used by forward or live trading.

To test FX TREND entries using the latest closed H1 moving-average slope
instead of Group4 mean reversion:

```powershell
$env:BACKTEST_FX_TREND_FOLLOWING_ENABLED="true"
```

The H1 bar becomes available one hour after its MT5 open timestamp, preventing
lookahead. This override is backtest-only.

### All-symbol unrestricted backtest

This backtest-only experiment evaluates all 12 symbols individually, permits
one open position per symbol, raises capacity to 12 positions, and bypasses
regime-symbol, RANGE-symbol, RANGE-edge, and strategy-level regime entry
restrictions. HMM regimes are still recorded, and RANGE positions retain
their broker-TP behavior.

```powershell
$env:BACKTEST_ALL_SYMBOLS_MODE="true"
$env:BACKTEST_UNRESTRICTED_REGIMES="true"
$env:REGIME_DISABLED_SYMBOLS=""

$env:BACKTEST_BAR_OFFSET="0"
py -3.13 main.py --backtest --backtest-source mt5
```

The result includes `symbol_audit`, with total and per-regime statistics for
each symbol. Set both experiment variables to `false` before a standard
portfolio backtest.

結果の`gross_total_pnl`はコスト控除前、`total_pnl`は控除後です。
`audit.transaction_cost_by_symbol`には銘柄別コストが表示されます。
バックテストは銘柄ごとの実際のバー時刻を使って同期され、新しいバーが
到着した銘柄だけを売買・SL/TP判定の対象にします。
`audit.mt5_profit_valued_orders`と
`audit.profit_value_per_price_unit_by_symbol`で、MT5の
`order_calc_profit`による口座通貨換算を確認できます。

## 通知設定

メール通知を設定するには、`main.py`でEmailNotificationチャネルを追加：

```python
from notification_manager import EmailNotification

email_channel = EmailNotification(
    smtp_server="smtp.gmail.com",
    smtp_port=587,
    smtp_username="your_email@gmail.com",
    smtp_password="your_app_password",
    from_email="your_email@gmail.com",
    to_emails=["recipient@example.com"],
)
self.notification_mgr.add_channel(email_channel)
```

## テスト

```bash
python -m pytest test_risk_manager.py -v
```

## ログ

ログファイルは `logs/` ディレクトリに保存されます。

## 注意点

- 本番環境での使用は十分なテストを行ってからにしてください
- リスク管理パラメータは自身のリスク許容度に合わせて調整してください
- MT5ブローカーの仕様（スリッページ、約定方式等）を確認してください

## 変更履歴

### v1.4 (2026-06-02)
- リファクタリング実施（モジュール分割）
- リスク管理機能強化
- エラーハンドリング改善
- 環境変数対応
- 通知機能追加
- パフォーマンス最適化（並列化）

### v1.3 (2026-05-28)
- ロット過大防止
- 市場時間外フィルター追加
- SL/TP二段階設定追加

### v1.2 (2026-05-27)
- ポジション数拡大
- ドローダウン閾値緩和

### v1.1 (2026-05-26)
- tradeableフラグ追加
- HMM diag化
