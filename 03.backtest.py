import pandas as pd
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib

# Matplotlibの日本語設定
try:
    import japanize_matplotlib
    plt.style.use('seaborn-v0_8-darkgrid')
    japanize_matplotlib.japanize()
except ImportError:
    pass

# ========= バックテスト設定 =========
DB_PATH = "market_features.db"
START_CAPITAL = 10000.0
TRANSACTION_COST = 0.0005 # 0.05%
LOT_SIZE = 0.01

# --- リスク管理設定 ---
TAKE_PROFIT_PCT = 0.004
STOP_LOSS_PCT = 0.004

# --- AIモデル設定 ---
MODEL_PATH = "trading_model.joblib"
# 04.model_builder.pyで学習に使ったのと同じ特徴量を指定
FEATURES_TO_USE = [
    'wap_1',
    'wap_5',
    'spread',
    'order_imbalance_1',
    'order_imbalance_5',
    'depth_imbalance_5',
    'volatility_60s',
]

# --- 1. 修正後の load_data 関数 ---
def load_data(db_path: str) -> pd.DataFrame:
    """DBからデータを読み込み、基本的な前処理を行う"""
    print(f"'{db_path}'からデータを読み込み中...")
    with sqlite3.connect(db_path) as conn:
        # モデルが必要とする全ての特徴量を読み込む
        cols_to_load = ['timestamp_utc', 'mid_price'] + FEATURES_TO_USE
        query = f"SELECT {', '.join(cols_to_load)} FROM market_features"
        df = pd.read_sql_query(query, conn)
    
    # タイムスタンプの形式を自動判定して変換
    try:
        # まず、文字列としての日時形式を試す
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
        print("タイムスタンプを文字列形式として変換しました。")
    except Exception as e1:
        try:
            # Unix timestamp（秒）として試す
            df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], unit='s')
            print("タイムスタンプをUnix timestamp（秒）として変換しました。")
        except Exception as e2:
            try:
                # Unix timestamp（ミリ秒）として試す
                df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], unit='ms')
                print("タイムスタンプをUnix timestamp（ミリ秒）として変換しました。")
            except Exception as e3:
                print(f"エラー: タイムスタンプの変換に失敗しました。")
                print(f"エラー詳細: {e1}, {e2}, {e3}")
                return pd.DataFrame()
    df.set_index('timestamp_utc', inplace=True)
    df.sort_index(inplace=True)
    
    # 必要な列のみでNaNをチェック
    essential_columns = FEATURES_TO_USE + ['mid_price']
    df = df.dropna(subset=essential_columns)
    
    print(f"データ準備完了。{len(df)}行")
    return df

# --- 2. AIシグナル生成関数 ---
def generate_ml_signals(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    """学習済みモデルを読み込み、取引シグナルを生成する"""
    print(f"'{model_path}' からAIモデルを読み込み中...")
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"エラー: モデルファイル '{model_path}' が見つかりません。")
        print("先に `ml_model_builder.py` を実行してモデルを作成してください。")
        return None
    
    print("AIモデルによる予測（シグナル生成）を実行中...")
    # モデルが学習した特徴量のみを、正しい順序で渡す
    X = df[model.feature_name_] 
    df['signal'] = model.predict(X)
    
    print("シグナル生成完了。")
    print("AIによるシグナル分布:")
    print(df['signal'].value_counts(normalize=True))
    return df

# --- 3. バックテスト実行関数 (AIモデル版) ---
def run_backtest_with_tp_sl(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    print("AIモデルによる固定TP/SLバックテストを実行中...")
    
    df['position'] = 0
    df['pnl'] = 0.0
    
    trade_details = []
    current_position = 0
    entry_price = 0.0
    tp_price = 0.0
    sl_price = 0.0
    
    for i in range(1, len(df)):
        current_price = df['mid_price'].iloc[i]
        
        # ポジションを持っている場合の決済処理
        if current_position != 0:
            exit_reason = None
            if current_position == 1: # 買い
                if current_price >= tp_price: exit_reason = 'TP'
                elif current_price <= sl_price: exit_reason = 'SL'
            elif current_position == -1: # 売り
                if current_price <= tp_price: exit_reason = 'TP'
                elif current_price >= sl_price: exit_reason = 'SL'
            
            if exit_reason:
                exit_price = current_price
                position_value = entry_price * LOT_SIZE
                profit_pct = (exit_price - entry_price) / entry_price if current_position == 1 else (entry_price - exit_price) / entry_price
                profit_usd = position_value * profit_pct
                total_cost = (position_value + (exit_price * LOT_SIZE)) * TRANSACTION_COST
                net_profit_usd = profit_usd - total_cost
                
                df.loc[df.index[i], 'pnl'] = net_profit_usd
                
                trade_details.append({
                    'EntryTime': df.index[i-1], 'ExitTime': df.index[i], 'EntryPrice': entry_price, 
                    'ExitPrice': exit_price, 'Profit_USD': net_profit_usd,
                    'EntrySignal': df['signal'].iloc[i-1], 'ExitSignal': exit_reason, 'Position': current_position
                })
                current_position = 0
        
        # ポジションを持っていない場合のエントリー処理
        if current_position == 0:
            signal = df['signal'].iloc[i]
            if signal in [1, -1]:
                current_position = signal
                entry_price = current_price
                if current_position == 1:
                    tp_price = entry_price * (1 + TAKE_PROFIT_PCT)
                    sl_price = entry_price * (1 - STOP_LOSS_PCT)
                else:
                    tp_price = entry_price * (1 - TAKE_PROFIT_PCT)
                    sl_price = entry_price * (1 + STOP_LOSS_PCT)

    # 資産曲線の計算
    equity = [START_CAPITAL]
    for pnl in df['pnl']:
        equity.append(equity[-1] + pnl)
    df['equity_curve'] = equity[1:]

    return df, trade_details

def analyze_performance(results_df: pd.DataFrame, trade_details: list = None):
    """バックテスト結果を分析し、主要指標を表示・プロットする"""
    print("\n--- バックテストパフォーマンス分析 ---")
    
    # 最終資産
    final_capital = results_df['equity_curve'].iloc[-1]
    
    # 総リターン（USD単位）
    total_return_usd = final_capital - START_CAPITAL
    total_return_pct = (final_capital / START_CAPITAL - 1) * 100
    
    # 年率リターン
    days = (results_df.index[-1] - results_df.index[0]).days
    if days > 0:
        annual_return_pct = ((1 + total_return_pct / 100)**(365.0 / days) - 1) * 100
        annual_return_usd = total_return_usd * (365.0 / days)
    else:
        annual_return_pct = 0
        annual_return_usd = 0

    # 年率ボラティリティ（USD単位）
    annual_volatility_usd = results_df['pnl'].std() * np.sqrt(len(results_df) / (days / 365.0)) if days > 0 else 0

    # シャープレシオ（USD単位）
    sharpe_ratio = (annual_return_usd / annual_volatility_usd) if annual_volatility_usd > 0 else 0
    
    # 最大ドローダウン
    rolling_max = results_df['equity_curve'].cummax()
    drawdown = (results_df['equity_curve'] - rolling_max) / rolling_max
    max_drawdown = drawdown.min() * 100
    
    # 取引回数（実際の取引詳細から取得）
    trade_count = len(trade_details) if trade_details else 0

    print(f"分析期間: {results_df.index.min()} to {results_df.index.max()} ({days}日間)")
    print(f"最終資産: ${final_capital:,.2f}")
    print(f"総リターン: ${total_return_usd:,.2f} ({total_return_pct:.2f}%)")
    print(f"年率リターン: ${annual_return_usd:,.2f} ({annual_return_pct:.2f}%)")
    print(f"年率ボラティリティ: ${annual_volatility_usd:.2f}")
    print(f"シャープレシオ: {sharpe_ratio:.2f}")
    print(f"最大ドローダウン: {max_drawdown:.2f}%")
    print(f"総取引回数: {int(trade_count)}")

    # 価格情報を表示
    print(f"\n--- 価格情報 ---")
    print(f"開始価格: ${results_df['mid_price'].iloc[0]:,.2f}")
    print(f"終了価格: ${results_df['mid_price'].iloc[-1]:,.2f}")
    print(f"最高価格: ${results_df['mid_price'].max():,.2f}")
    print(f"最安価格: ${results_df['mid_price'].min():,.2f}")
    print(f"価格変動幅: {((results_df['mid_price'].max() - results_df['mid_price'].min()) / results_df['mid_price'].min() * 100):.2f}%")

    # 3つのサブプロットを作成（価格、資産曲線、ドローダウン）
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 16), gridspec_kw={'height_ratios': [2, 2, 1]}, sharex=True)
    
    # 1. 価格チャート（エントリー・エグジット矢印付き）
    ax1.plot(results_df.index, results_df['mid_price'], label='価格', color='black', linewidth=1)
    
    # MT5スタイルのエントリー・エグジット矢印を追加
    if trade_details:
        for trade in trade_details:
            entry_time = pd.to_datetime(trade['EntryTime'])
            exit_time = pd.to_datetime(trade['ExitTime'])
            entry_price = trade['EntryPrice']
            exit_price = trade['ExitPrice']
            position = trade['Position']
            profit = trade['Profit_USD']
            
            # エントリーマーカー
            if position == 1:  # 買い
                ax1.scatter(entry_time, entry_price, color='green', s=100, marker='^', zorder=5)
                ax1.text(entry_time, entry_price - 100, f'BUY\n${entry_price:.0f}', 
                        ha='center', va='top', fontsize=8, color='green', weight='bold')
            else:  # 売り
                ax1.scatter(entry_time, entry_price, color='red', s=100, marker='v', zorder=5)
                ax1.text(entry_time, entry_price + 100, f'SELL\n${entry_price:.0f}', 
                        ha='center', va='bottom', fontsize=8, color='red', weight='bold')
            
            # エグジットマーカー
            if position == 1:  # 買いポジションのクローズ
                ax1.scatter(exit_time, exit_price, color='blue', s=100, marker='v', zorder=5)
                ax1.text(exit_time, exit_price + 100, f'CLOSE\n${exit_price:.0f}', 
                        ha='center', va='bottom', fontsize=8, color='blue', weight='bold')
            else:  # 売りポジションのクローズ
                ax1.scatter(exit_time, exit_price, color='blue', s=100, marker='^', zorder=5)
                ax1.text(exit_time, exit_price - 100, f'CLOSE\n${exit_price:.0f}', 
                        ha='center', va='top', fontsize=8, color='blue', weight='bold')
            
            # エントリーからエグジットへの矢印（MT5スタイル）
            arrow_color = 'green' if profit > 0 else 'red'
            ax1.annotate('', xy=(exit_time, exit_price), xytext=(entry_time, entry_price),
                        arrowprops=dict(arrowstyle='->', color=arrow_color, lw=2, alpha=0.7))
            
            # 利益/損失の表示
            mid_time = entry_time + (exit_time - entry_time) / 2
            mid_price = (entry_price + exit_price) / 2
            profit_text = f'${profit:.2f}' if profit > 0 else f'-${abs(profit):.2f}'
            ax1.text(mid_time, mid_price, profit_text, 
                    ha='center', va='center', fontsize=8, 
                    color=arrow_color, weight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax1.set_title('価格チャート（エントリー・エグジット矢印）', fontsize=16)
    ax1.set_ylabel('価格 ($)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 資産曲線
    ax2.plot(results_df.index, results_df['equity_curve'], label='戦略資産曲線', color='blue', linewidth=2)
    ax2.axhline(y=START_CAPITAL, color='gray', linestyle='--', alpha=0.7, label='初期資金')
    ax2.set_title('資産曲線', fontsize=16)
    ax2.set_ylabel('資産 ($)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. ドローダウン
    ax3.fill_between(drawdown.index, drawdown * 100, 0, color='red', alpha=0.3)
    ax3.set_title('ドローダウン (%)', fontsize=16)
    ax3.set_ylabel('ドローダウン (%)', fontsize=12)
    ax3.set_xlabel('日時', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("backtest_results.png", dpi=300, bbox_inches='tight')
    print("\nバックテスト結果のグラフを 'backtest_results.png' に保存しました。")
    plt.show()

# --- 4. 修正後の main 関数 ---
def main():
    """メイン実行関数"""
    start_time = time.time()
    
    df = load_data(DB_PATH)
    if len(df) < 1000: return
        
    df_with_signal = generate_ml_signals(df, MODEL_PATH)
    if df_with_signal is None: return
    
    results_df, trade_details = run_backtest_with_tp_sl(df_with_signal)
    
    if not trade_details:
        print("\n期間中に取引は発生しませんでした。")
        return

    # 取引履歴の詳細表示
    print("\n--- 取引履歴 ---")
    if trade_details:
        for i, trade in enumerate(trade_details, 1):
            print(f"取引 {i}:")
            print(f"  エントリー: {trade['EntryTime']} @ ${trade['EntryPrice']:.2f}")
            print(f"  エグジット: {trade['ExitTime']} @ ${trade['ExitPrice']:.2f}")
            print(f"  ポジション: {'買い' if trade['Position'] == 1 else '売り'}")
            print(f"  利益: ${trade['Profit_USD']:.2f}")
            print(f"  エグジット理由: {trade['ExitSignal']}")
            print()
    else:
        print("取引履歴がありません。")
    
    # パフォーマンス分析とグラフ表示
    analyze_performance(results_df, trade_details)

    end_time = time.time()
    print(f"\n--- バックテスト完了 (総実行時間: {end_time - start_time:.2f} 秒) ---")

if __name__ == "__main__":
    main()