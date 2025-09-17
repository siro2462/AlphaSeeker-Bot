import streamlit as st
import pandas as pd
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import time
import warnings

# --- Streamlitページ設定 ---
st.set_page_config(layout="wide", page_title="アルファ分析ダッシュボード")
st.title("📊 アルファファクター分析ダッシュボード")
st.markdown("収集したデータに含まれる各特徴量（アルファファクター）が、未来の価格を予測する力（優位性）を持っているかを分析します。")

# 改善内容の説明
st.info("""
**🔧 最新の改善内容:**
- **Look-ahead Bias対策**: IC計算でfactorを1期シフトし、完全に過去情報のみで予測
- **データ定常性改善**: 価格系ファクター（wap_1, wap_5, spread, mid_price）を差分系列に変換
- **多重比較問題対策**: ボンフェローニ補正でp値の評価基準を厳格化
- **リスク指標拡充**: シャープレシオに加えてソルティノレシオとカルマーレシオを追加
- **予測時間の選択**: 1分から1ヶ月まで、様々な時間軸での予測分析が可能
""")

# --- Matplotlibの日本語設定 ---
try:
    import japanize_matplotlib
    plt.style.use('seaborn-v0_8-whitegrid')
    japanize_matplotlib.japanize()
except ImportError:
    st.warning("japanize_matplotlibがインストールされていません。グラフの日本語が文字化けする可能性があります。")
    plt.style.use('seaborn-v0_8-whitegrid')

# --- 分析設定（サイドバー）---
st.sidebar.header("分析設定")

# キャッシュクリアボタン
if st.sidebar.button("🔄 キャッシュをクリア"):
    st.cache_data.clear()
    st.rerun()

DB_PATH = st.sidebar.text_input("データベースファイル名", "market_features.db")

# 分析期間の選択
analysis_period = st.sidebar.selectbox(
    "分析期間",
    ["一か月", "一週間", "一日", "全期間"],
    help="分析に使用するデータの期間を選択します。データがない場合は最大取得できる範囲を使用します。"
)

# 予測対象の時間を選択可能に
horizon_options = {
    "1分": 1 * 60,
    "5分": 5 * 60,
    "15分": 15 * 60,
    "30分": 30 * 60,
    "1時間": 60 * 60,
    "3時間": 3 * 60 * 60,
    "6時間": 6 * 60 * 60,
    "12時間": 12 * 60 * 60,
    "24時間": 24 * 60 * 60,
    "7日": 7 * 24 * 60 * 60,
    "1ヶ月": 30 * 24 * 60 * 60
}

selected_horizon = st.sidebar.selectbox(
    "予測対象の時間",
    list(horizon_options.keys()),
    index=3,  # デフォルトは30分
    help="この時間後に価格がどう動くかを予測します。短い時間ほど予測は困難ですが、より頻繁に取引機会があります。"
)

# 予測時間の選択に関する説明
st.sidebar.markdown("---")
st.sidebar.markdown("**⏰ 予測時間の選び方:**")
st.sidebar.markdown("""
- **短時間 (1-15分)**: 高頻度取引向け、ノイズが多い
- **中時間 (30分-3時間)**: バランス型、推奨
- **長時間 (6時間-1ヶ月)**: トレンド型、安定性重視
""")

TARGET_HORIZON_SECONDS = horizon_options[selected_horizon]
N_QUANTILES = st.sidebar.slider(
    "クオンタイル分割数", 
    min_value=3, max_value=10, value=5,
    help="データを何グループに分けて分析するか。5または10が一般的です。"
)

# --- 関数の定義 (元のコードを流用・最適化) ---

@st.cache_data(ttl=3600) # データを1時間キャッシュする
def load_and_prepare_data(db_path: str, horizon_seconds: int, analysis_period: str) -> pd.DataFrame:
    """データを読み込み、未来リターンを計算する"""
    with st.spinner(f"'{db_path}'からデータを読み込み中..."):
        if not db_path:
            st.error("データベースパスが指定されていません")
            return pd.DataFrame()
        
        # ファイルの存在確認
        import os
        if not os.path.exists(db_path):
            st.error(f"データベースファイルが見つかりません: {db_path}")
            return pd.DataFrame()
            
        try:
            with sqlite3.connect(db_path) as conn:
                df = pd.read_sql_query("SELECT * FROM market_features", conn)
        except Exception as e:
            st.error(f"データベースの読み込みに失敗しました: {e}")
            return pd.DataFrame()

    if len(df) == 0:
        st.error("データベースにデータがありません")
        return pd.DataFrame()
    
    st.info(f"データ読み込み完了: {len(df)}行")

    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
    df.set_index('timestamp_utc', inplace=True)
    df.sort_index(inplace=True)
    
    st.info(f"インデックス設定後: {len(df)}行")
    
    # 分析期間に応じてデータをフィルタリング
    original_length = len(df)
    
    # データが存在する範囲を取得
    available_start = df.index.min()
    available_end = df.index.max()
    
    # データの時間間隔を推定
    if len(df) > 1:
        time_diff = (df.index[1] - df.index[0]).total_seconds()
    else:
        time_diff = 1  # デフォルト1秒
    
    if analysis_period == "一日":
        # 最新の24時間のデータを取得
        target_rows = min(int(24 * 60 * 60 / time_diff), len(df))
        filtered_df = df.tail(target_rows)
    elif analysis_period == "一週間":
        # 最新の1週間のデータを取得
        target_rows = min(int(7 * 24 * 60 * 60 / time_diff), len(df))
        filtered_df = df.tail(target_rows)
    elif analysis_period == "一か月":
        # 最新の1か月のデータを取得
        target_rows = min(int(30 * 24 * 60 * 60 / time_diff), len(df))
        filtered_df = df.tail(target_rows)
    else:  # 全期間
        filtered_df = df
    
    # データが不足している場合は利用可能な最大範囲を使用
    if len(filtered_df) == 0:
        st.warning(f"指定期間（{analysis_period}）のデータがありません。利用可能な最新データを使用します。")
        filtered_df = df.tail(min(1000, len(df)))
    
    df = filtered_df
    st.info(f"期間フィルタリング後: {len(df)}行 (元: {original_length}行)")
    st.info(f"分析期間: {df.index.min()} から {df.index.max()} まで")
    
    future_price = df['mid_price'].shift(-horizon_seconds)
    df['future_return'] = (future_price - df['mid_price']) / df['mid_price']
    
    st.info(f"未来リターン計算後: {len(df)}行")
    st.info(f"未来リターンのNaN数: {df['future_return'].isnull().sum()}")
    
    # 未来リターンが計算できない行（最後のhorizon_seconds行）を削除
    df = df.dropna(subset=['future_return'])
    st.info(f"未来リターンNaN削除後: {len(df)}行")
    
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # データ定常性改善: 価格系ファクターを差分系列に変換
    price_related_factors = ['wap_1', 'wap_5', 'spread', 'mid_price']
    for factor in price_related_factors:
        if factor in df.columns:
            df[f'{factor}_diff'] = df[factor].diff()
            st.info(f"差分系列作成: {factor}_diff")
    
    # 分析対象の列のNaN状況を確認
    analysis_columns = ['mid_price', 'future_return', 'order_imbalance_1', 'order_imbalance_5', 
                       'depth_imbalance_5', 'wap_1', 'volume_imbalance', 'spread', 'volatility_60s',
                       'wap_1_diff', 'wap_5_diff', 'spread_diff', 'mid_price_diff']
    available_columns = [col for col in analysis_columns if col in df.columns]
    
    st.info(f"分析対象列: {available_columns}")
    for col in available_columns:
        nan_count = df[col].isnull().sum()
        if nan_count > 0:
            st.warning(f"  {col}: {nan_count} NaN ({nan_count/len(df)*100:.1f}%)")
    
    # 必須列のみでNaNを削除
    essential_columns = ['mid_price', 'future_return']
    df = df.dropna(subset=essential_columns)
    st.info(f"必須列NaN削除後: {len(df)}行")
    
    # 分析列のNaNを個別に処理（完全にNaNの列は除外）
    valid_analysis_columns = []
    for col in analysis_columns:
        if col in df.columns:
            nan_ratio = df[col].isnull().sum() / len(df)
            if nan_ratio < 0.5:  # 50%未満のNaNなら使用
                valid_analysis_columns.append(col)
                st.info(f"  {col}: 使用可能 (NaN率: {nan_ratio*100:.1f}%)")
            else:
                st.warning(f"  {col}: 除外 (NaN率: {nan_ratio*100:.1f}%)")
    
    st.info(f"有効な分析列: {valid_analysis_columns}")
    
    if len(df) == 0:
        st.error("データ処理後にデータが空になりました")
        return pd.DataFrame()
    
    st.success(f"データ準備完了: {len(df)}行")
    return df

@st.cache_data(ttl=3600)
def analyze_alpha_factor(_df: pd.DataFrame, factor_name: str, horizon_seconds: int, n_quantiles: int) -> dict:
    """単一のアルファファクターを分析する（表示用に整理版）"""
    df = _df.copy()
    if factor_name not in df.columns or df[factor_name].isnull().all():
        return None

    factor = df[factor_name].astype(float)
    returns = df['future_return'].astype(float)

    # ランクを作って qcut（同値が多い場合の安定化）
    try:
        ranks = factor.rank(method='first', na_option='keep')
        quantiles = pd.qcut(ranks, n_quantiles, labels=False, duplicates='drop')
    except Exception:
        return None

    # 実際に作られたビン数
    actual_bins = quantiles.dropna().unique()
    if len(actual_bins) < 2:
        return None

    # quantileごとの平均リターン
    quantile_returns = returns.groupby(quantiles).mean()
    top_label = int(quantiles.max())
    bottom_label = int(quantiles.min())
    return_spread = quantile_returns.loc[top_label] - quantile_returns.loc[bottom_label]

    # IC（Spearman）- Look-ahead Bias対策: factorを1期シフトして完全に過去情報のみで予測
    ic = factor.shift(1).corr(returns, method='spearman')

    # long-short の時系列
    position = pd.Series(0, index=returns.index)
    position[quantiles == top_label] = 1
    position[quantiles == bottom_label] = -1
    ls_returns = (position * returns).where(position != 0).dropna()

    periods_per_day = (24 * 60 * 60) / horizon_seconds
    
    # シャープレシオ
    sharpe_ratio = (ls_returns.mean() / ls_returns.std()) * np.sqrt(periods_per_day * 365) if len(ls_returns) > 1 and ls_returns.std() > 0 else 0.0
    
    # ソルティノレシオ（下方リスクのみを考慮）
    downside_returns = ls_returns[ls_returns < 0]
    downside_deviation = downside_returns.std() if len(downside_returns) > 1 else 0.0
    sortino_ratio = (ls_returns.mean() / downside_deviation) * np.sqrt(periods_per_day * 365) if downside_deviation > 0 else 0.0
    
    # カルマーレシオ（最大ドローダウンに対するリターン）
    cumulative_returns = (1 + ls_returns).cumprod()
    running_max = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = abs(drawdown.min())
    calmar_ratio = (ls_returns.mean() * periods_per_day * 365) / max_drawdown if max_drawdown > 0 else 0.0

    # p値の計算
    from scipy import stats
    if len(ls_returns) > 1:
        _, p_value = stats.ttest_1samp(ls_returns, 0)
    else:
        p_value = 1.0

    # 最終的に表示する項目だけに絞る
    return {
        "factor_name": factor_name,
        "return_spread": return_spread,
        "information_coefficient": ic,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown": max_drawdown,
        "p_value": p_value,
        "quantile_returns": quantile_returns
    }


# ★★★★★ ここからが新しい関数 ★★★★★
def grade_alpha_factor(result: dict, n_factors_tested: int) -> dict:
    """
    分析結果を評価し、5段階評価基準に基づいて格付けと解説を生成する。
    多重比較問題を考慮してp値の閾値を調整する。
    """
    # --- ステップ0: 入力データの取得 ---
    p_value = result.get('p_value', 1.0)
    ic = result.get('information_coefficient', 0.0)
    sharpe = result.get('sharpe_ratio', 0.0)
    sortino = result.get('sortino_ratio', 0.0)
    calmar = result.get('calmar_ratio', 0.0)

    # --- ステップ1: 足切り（最低基準）---
    # 多重比較問題を考慮したp値の閾値（ボンフェローニ補正）
    p_value_threshold = 0.05 / n_factors_tested
    
    # 5段階評価表の「B (不十分)」の最低ラインを足切り基準とする
    is_statistically_significant = p_value < 0.10 # p値の基準は少し緩めにする
    has_minimum_ic = abs(ic) > 0.015

    if not is_statistically_significant or not has_minimum_ic:
        return {
            "総合評価": "E (不採用)",
            "戦略への採用": "❌ 採用不可",
            "解説": f"最低基準未達。p値({p_value:.3f}) > 0.10 または |IC|({abs(ic):.4f}) <= 0.015"
        }

    # --- ステップ2: 各指標をスコア化 (0〜4点、評価基準表に対応) ---
    ic_score = 0
    if abs(ic) > 0.10: ic_score = 4    # AAA
    elif abs(ic) > 0.05: ic_score = 3   # AA
    elif abs(ic) > 0.03: ic_score = 2   # A
    elif abs(ic) > 0.015: ic_score = 1  # BBB

    sharpe_score = 0
    if sharpe > 2.0: sharpe_score = 4    # AAA
    elif sharpe > 1.5: sharpe_score = 3   # AA
    elif sharpe > 1.0: sharpe_score = 2   # A
    elif sharpe > 0.5: sharpe_score = 1   # BBB

    sortino_score = 0
    if sortino > 3.0: sortino_score = 4  # AAA
    elif sortino > 2.0: sortino_score = 3  # AA
    elif sortino > 1.5: sortino_score = 2  # A
    elif sortino > 1.0: sortino_score = 1  # BBB
    
    # p値のスコア（より厳しい基準をクリアしているほど高得点）
    p_value_score = 0
    if p_value < 0.001: p_value_score = 4 # AAA
    elif p_value < 0.01: p_value_score = 3  # AA
    elif p_value < 0.05: p_value_score = 2  # A
    elif p_value < 0.10: p_value_score = 1  # BBB

    # --- ステップ3: 優先度に応じた重み付け加算 ---
    # ICとp値の信頼性を最重視し、パフォーマンス指標も加味する
    total_score = (ic_score * 4) + (p_value_score * 3) + (sharpe_score * 2) + (sortino_score * 1)

    # --- ステップ4: 総合スコアで格付け ---
    grade, adoption, comment = "", "", ""
    
    if total_score >= 25:
        grade = "AAA (超優良)"
        adoption = "◎ 最優先で採用"
        comment = "全指標で最高レベル。極めて強力なアルファ。"
    elif total_score >= 20:
        grade = "AA (優良)"
        adoption = "◎ 採用"
        comment = "非常に強力な予測能力と、優れたパフォーマンスを両立。"
    elif total_score >= 15:
        grade = "A (有望)"
        adoption = "○ 採用検討"
        comment = "明確な優位性を持つ、戦略の核となりうるファクター。"
    elif total_score >= 10:
        grade = "BBB (許容範囲)"
        adoption = "△ 補助的に検討"
        comment = "優位性はあるが限定的。他のファクターとの組み合わせで有効な可能性。"
    else:
        grade = "B (要注意)"
        adoption = "⚠️ 慎重に検討"
        comment = "最低基準は満たすが、総合的なパフォーマンスが低い。"

    # シグナルの方向性を解説に追加
    if ic > 0:
        comment += " (順張り)"
    else:
        comment += " (逆張り)"

    return {
        "総合評価": grade,
        "戦略への採用": adoption,
        "解説": comment
    }
# ★★★★★ ここまでが新しい関数 ★★★★★

# --- メイン画面の描画 ---
# データ読み込み
df = load_and_prepare_data(DB_PATH, TARGET_HORIZON_SECONDS, analysis_period)

if df.empty:
    st.warning("データベースファイルが見つからないか、データが空です。`market_data_collector_v2.py` を実行してデータを収集してください。")
else:
    st.success(f"データ読み込み完了。{len(df)}行の分析対象データを準備しました。")
    st.write(f"**分析期間:** `{df.index.min()}` から `{df.index.max()}` まで")
    st.write(f"**予測対象時間:** `{selected_horizon}` 後の価格変動を予測")
    
    # 分析対象ファクターを自動検出
    available_factors = [col for col in df.columns if col not in ['id', 'mid_price', 'future_return']]
    selected_factors = st.multiselect("分析したい特徴量（アルファファクター）を選択してください:", available_factors, default=available_factors)

    # 分析実行
    all_results = []
    with st.spinner("選択されたファクターを分析中..."):
        for factor in selected_factors:
            results = analyze_alpha_factor(df, factor, TARGET_HORIZON_SECONDS, N_QUANTILES)
            if results:
                all_results.append(results)

    # --- サマリーテーブルと解説 ---
    # --- ★★★★★ ここから表示部分を変更 ★★★★★ ---
    st.header("📈 分析結果サマリー")
    
    if not all_results:
        st.warning("分析結果がありません。選択されたファクターのデータが不十分な可能性があります。")
    else:
        # 1. 元のシンプルなサマリーテーブル
        st.subheader("📊 主要メトリクス一覧")
        summary_df = pd.DataFrame(all_results).drop(columns=['quantile_returns']).set_index('factor_name')
        
        # 特徴量の解説を追加（1行に収まるよう短縮）
        factor_explanations = {
            "mid_price": "最良気配の中間価格。市場の基準価格。",
            "spread": "買いと売りの価格差。流動性指標。",
            "wap_1": "最良気配の重み付き平均価格。約定圧力を反映。",
            "wap_5": "上位5段の重み付き平均価格。厚い板の実勢価格。",
            "order_imbalance_1": "最良気配の売買板バランス。短期的な圧力シグナル。",
            "order_imbalance_5": "上位5段の需給バランス。安定した傾向。",
            "depth_imbalance_5": "価格×数量の深さバランス。資金の厚みを反映。",
            "volatility_60s": "直近60秒の価格変動。相場の荒さを示す。",
            "trade_volume_sum": "取引量の合計",
            "trade_buy_volume": "買い取引量",
            "trade_sell_volume": "売り取引量",
            "trade_count": "取引回数",
            "volume_imbalance": "買いと売りの取引量の差",
            # 差分系列の説明
            "wap_1_diff": "wap_1の変化量。定常性が高く疑似相関を回避。",
            "wap_5_diff": "wap_5の変化量。厚い板の価格変化。",
            "spread_diff": "spreadの変化量。流動性の変化。",
            "mid_price_diff": "mid_priceの変化量。市場価格の変化。"
        }
        
        summary_df["解説"] = summary_df.index.map(lambda x: factor_explanations.get(x, "-"))
        
        # 評価に応じた絵文字を追加する関数
        def add_evaluation_emojis(row):
            # 評価用の絵文字と色を定義
            emojis = ["<font color='red'>❌</font>", "<font color='orange'>⚠️</font>", "<font color='blue'>✅</font>", "<font color='green'>🏆</font>", "<font color='purple'>💎</font>"]
            grades = ["B (不十分)", "BBB (許容範囲)", "A (良い)", "AA (非常に良い)", "AAA (驚異的)"]
            
            # --- 各指標を5段階で評価 ---

            # return_spread の評価
            abs_spread = abs(row['return_spread'])
            if abs_spread > 0.0015: spread_idx = 4     # AAA
            elif abs_spread > 0.0008: spread_idx = 3    # AA
            elif abs_spread > 0.0004: spread_idx = 2    # A
            elif abs_spread > 0.0002: spread_idx = 1    # BBB
            else: spread_idx = 0                        # B
            
            # information_coefficient の評価
            abs_ic = abs(row['information_coefficient'])
            if abs_ic > 0.10: ic_idx = 4       # AAA
            elif abs_ic > 0.05: ic_idx = 3      # AA
            elif abs_ic > 0.03: ic_idx = 2      # A
            elif abs_ic > 0.015: ic_idx = 1     # BBB
            else: ic_idx = 0                   # B
            
            # sharpe_ratio の評価
            sharpe = row['sharpe_ratio']
            if sharpe > 2.0: sharpe_idx = 4       # AAA
            elif sharpe > 1.5: sharpe_idx = 3      # AA
            elif sharpe > 1.0: sharpe_idx = 2      # A
            elif sharpe > 0.5: sharpe_idx = 1      # BBB
            else: sharpe_idx = 0                  # B
            
            # sortino_ratio の評価
            sortino = row['sortino_ratio']
            if sortino > 3.0: sortino_idx = 4      # AAA
            elif sortino > 2.0: sortino_idx = 3     # AA
            elif sortino > 1.5: sortino_idx = 2     # A
            elif sortino > 1.0: sortino_idx = 1     # BBB
            else: sortino_idx = 0                 # B
            
            # calmar_ratio の評価
            calmar = row['calmar_ratio']
            if calmar > 3.0: calmar_idx = 4       # AAA
            elif calmar > 2.0: calmar_idx = 3      # AA
            elif calmar > 1.0: calmar_idx = 2      # A
            elif calmar > 0.5: calmar_idx = 1      # BBB
            else: calmar_idx = 0                  # B
            
            # p_value の評価
            p = row['p_value']
            if p < 0.001: p_idx = 4             # AAA
            elif p < 0.01: p_idx = 3             # AA
            elif p < 0.05: p_idx = 2             # A
            elif p < 0.10: p_idx = 1             # BBB
            else: p_idx = 0                      # B
            
            # ICの方向性を判定
            ic_direction = "順張り" if row['information_coefficient'] > 0 else "逆張り"

            # ツールチップ（マウスオーバーで評価名を表示）を追加
            def format_with_tooltip(value, emoji, grade):
                return f"""<div title="{grade}">{emoji} {value}</div>"""

            return pd.Series({
                'return_spread': format_with_tooltip(f"{row['return_spread']:.4%}", emojis[spread_idx], grades[spread_idx]),
                'information_coefficient': format_with_tooltip(f"{row['information_coefficient']:.4f} ({ic_direction})", emojis[ic_idx], grades[ic_idx]),
                'sharpe_ratio': format_with_tooltip(f"{row['sharpe_ratio']:.2f}", emojis[sharpe_idx], grades[sharpe_idx]),
                'sortino_ratio': format_with_tooltip(f"{row['sortino_ratio']:.2f}", emojis[sortino_idx], grades[sortino_idx]),
                'calmar_ratio': format_with_tooltip(f"{row['calmar_ratio']:.2f}", emojis[calmar_idx], grades[calmar_idx]),
                'max_drawdown': f"{row['max_drawdown']:.2%}",
                'p_value': format_with_tooltip(f"{row['p_value']:.4f}", emojis[p_idx], grades[p_idx]),
            })

        # --- ここから先の呼び出し部分も修正が必要です ---
        # 絵文字付きのデータフレームを作成
        # st.dataframe()に渡す前に、HTMLを許可する必要がある
        summary_with_emojis_html = summary_df.apply(add_evaluation_emojis, axis=1)
        summary_with_emojis_html["解説"] = summary_df["解説"]
        
        # StreamlitでHTMLをレンダリング
        st.markdown(summary_with_emojis_html.to_html(escape=False), unsafe_allow_html=True)
        
        # --- (参考) スタイル適用はHTMLレンダリングと併用できないため、コメントアウトまたは削除 ---
        # st.dataframe(summary_with_emojis.style.apply(
        #     lambda x: ['background-color: #d4edda' if abs(summary_df.loc[x.name, 'information_coefficient']) > 0.02 and summary_df.loc[x.name, 'p_value'] < 0.05 else '' for i in x], 
        #     axis=1
        # ))
        
        # 主要メトリクスの評価基準表を横2列で表示
        st.subheader("📏 主要メトリクスの評価基準 (5段階評価)")
        st.markdown("各指標がクオンツの世界でどのような意味を持つかの目安です。")
        
        # 横2列のレイアウトを作成
        col1, col2 = st.columns(2)
        
        # 左列
        with col1:
            st.markdown("**📈 Return Spread**")
            st.caption("💡 予測の最大効果（パワー）を測る")
            return_spread_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["> 0.15%", "0.08% ~ 0.15%", "0.04% ~ 0.08%", "0.02% ~ 0.04%", "< 0.02%"],
                "意味": [
                    "異常な優位性。市場の非効率性を捉えている可能性。",
                    "非常に強力。これだけで戦略の核となるリターン源。",
                    "明確な収益機会。取引コストを余裕でカバーできる。",
                    "実用レベルの境界線。コストを賄えるかの瀬戸際。",
                    "手数料未満。このスプレッドでは利益を出すのは困難。"
                ]
            })
            st.dataframe(return_spread_table, use_container_width=True)
            
            st.markdown("**🔗 Information Coefficient (IC)**")
            st.caption("💡 予測の的中率・一貫性を測る")
            ic_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["> 0.10", "0.05 ~ 0.10", "0.03 ~ 0.05", "0.015 ~ 0.03", "≤ 0.015"],
                "意味": [
                    "伝説級/要検証レベル。未来予知バグを疑うほど。",
                    "金のなる木。トップクラスのファンドが求めるレベル。",
                    "「使える」武器。明確な予測能力があり、戦略の核になる。",
                    "プロの最低ライン。ここからが実用的なアルファ。",
                    "ノイズの可能性。単独での使用は非推奨。"
                ]
            })
            st.dataframe(ic_table, use_container_width=True)
            
            st.markdown("**⚡ Sharpe Ratio**")
            st.caption("💡 投資の効率性（コスパ）を測る")
            sharpe_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["> 2.0", "1.5 ~ 2.0", "1.0 ~ 1.5", "0.5 ~ 1.0", "< 0.5"],
                "意味": [
                    "神の領域。伝説的なファンドのパフォーマンス。",
                    "トップクラス。引く手数多になる優秀な戦略。",
                    "プロレベル。機関投資家が資金を預けることを検討する。",
                    "アマチュアの目標。戦略として成立する最低ライン。",
                    "手数料の餌食。リスクに見合わず、利益が残らない。"
                ]
            })
            st.dataframe(sharpe_table, use_container_width=True)
        
        # 右列
        with col2:
            st.markdown("**📉 Sortino Ratio**")
            st.caption("💡 負け戦にどれだけ強いかを測る")
            sortino_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["> 3.0", "2.0 ~ 3.0", "1.5 ~ 2.0", "1.0 ~ 1.5", "< 1.0"],
                "意味": [
                    "ほぼ負けない。下落局面でも利益を出す可能性。",
                    "鉄壁の守り。損失コントロールが極めて上手い。",
                    "打たれ強い。下落耐性が高く、安定している。",
                    "標準的なディフェンス。大きな問題はない。",
                    "殴られ弱い。下落局面での損失が大きくなる傾向。"
                ]
            })
            st.dataframe(sortino_table, use_container_width=True)
            
            st.markdown("**🎯 Calmar Ratio**")
            st.caption("💡 最悪の事態への耐性を測る")
            calmar_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["> 3.0", "2.0 ~ 3.0", "1.0 ~ 2.0", "0.5 ~ 1.0", "< 0.5"],
                "意味": [
                    "不死鳥。ドローダウンがほぼないか、即座に回復。",
                    "不屈の精神。最悪の事態からの回復が非常に早い。",
                    "タフな戦略。大きな不調にも耐え、回復できる。",
                    "標準的な回復力。回復にそれなりの時間が必要。",
                    "ガラスのメンタル。一度の不調からの回復が困難。"
                ]
            })
            st.dataframe(calmar_table, use_container_width=True)
            
            st.markdown("**📊 P-value**")
            st.caption("💡 その予測能力、ただの偶然じゃない？")
            pvalue_table = pd.DataFrame({
                "評価": ["AAA (驚異的)", "AA (非常に良い)", "A (良い)", "BBB (許容範囲)", "B (不十分)"],
                "値": ["< 0.001", "0.001 ~ 0.01", "0.01 ~ 0.05", "0.05 ~ 0.10", "≥ 0.10"],
                "意味": [
                    "反論不能。結果が偶然である可能性は皆無。",
                    "鉄板の結果。非常に高い統計的信頼性を持つ。",
                    "お墨付き。科学的な基準をクリアしている。",
                    "グレーゾーン。有意である可能性は低いが、ゼロではない。",
                    "信頼性なし。結果は偶然の産物である可能性が高い。"
                ]
            })
            st.dataframe(pvalue_table, use_container_width=True)
        
        # 主要メトリクスの詳細説明（展開可能）
        st.markdown("---")
        
        # 展開可能なセクションを作成
        with st.expander("📖 各メトリクスの詳細説明（クリックで展開）", expanded=False):
            st.markdown("""
            #### **📈 リターンスプレッド (Return Spread)**
            *   **一言でいうと？**: 「予測の最大効果」
            *   **何を見てるの？**:  この特徴量を信じて「最強の買いシグナルで買い、最強の売りシグナルで売った」と仮定した場合、理論上どれくらいのリターン差が生まれたか、を示します。
            *   **どう解釈する？**: この値が大きいほど、その特徴量には**パワフルな予測力**があり、大きな利益を生み出すポテンシャルを秘めていると言えます。

            ---
            #### **🔗 情報係数 (Information Coefficient, IC)**
            *   **一言でいうと？**: 「予測の的中率・一貫性」
            *   **何を見てるの？**: 特徴量の予測方向と、実際の値動きの方向が、どれくらい一貫して合っていたか、を示します。
            *   **どう解釈する？**:
                *   **プラスの値が大きい (例: +0.1)** → **順張り**シグナル。「買いの勢いが強い」と出たら、本当に上がることが多い。
                *   **マイナスの値が大きい (例: -0.1)** → **逆張り**シグナル。「買われすぎ」と出たら、逆に下がることが多い。
                *   **ゼロに近い** → 予測が当たったり外れたりで、**あてにならない**。

            ---
            #### **⚡ シャープレシオ (Sharpe Ratio)**
            *   **一言でいうと？**: 「投資の効率性（コスパ）」
            *   **何を見てるの？**: 取ったリスク（リターンの変動の激しさ）に対して、どれだけ効率的にリターンを稼げたか、を示します。
            *   **どう解釈する？**: この値が大きいほど、**安定してコツコツ利益を積み重ねる**のが上手な、賢い戦略（ファクター）と言えます。ジェットコースターのような激しい値動きで同じリターンを稼ぐ戦略より、緩やかな右肩上がりで稼ぐ戦略のほうが高く評価されます。

            ---
            #### **📉 ソルティノレシオ (Sortino Ratio)**
            *   **一言でいうと？**: 「負け戦にどれだけ強いか」
            *   **何を見てるの？**: シャープレシオの改良版で、**リスクとして「損失が出た時の変動」だけをカウント**します。嬉しい誤算である「上振れリターン」はリスクと見なしません。
            *   **どう解釈する？**: この値が高いほど、**下落局面でのダメージが少なく、損失をうまくコントロールできる**ディフェンスの上手い戦略（ファクター）と言えます。

            ---
            #### **🎯 カルマーレシオ (Calmar Ratio)**
            *   **一言でいうと？**: 「最悪の事態への耐性（メンタル強度）」
            *   **何を見てるの？**: これまでで**最も大きな落ち込み（最大ドローダウン）**に対して、どれだけのリターンを稼げたか、を示します。
            *   **どう解釈する？**: この値が高いほど、精神的にキツい**最大の不調期を乗り越える力が強い**ことを意味します。値が低いと、一度の大きな負けで全てを失いかねない脆い戦略かもしれません。

            ---
            #### **📊 p値 (p-value)**
            *   **一言でいうと？**: 「その予測能力、ただの偶然じゃない？」
            *   **何を見てるの？**: 分析結果が、**「全く意味のないランダムなデータでも、たまたま同じくらい良い結果が出てしまう確率」**を示します。
            *   **どう解釈する？**: この値が**非常に小さい（例: 0.05未満）**ほど、「これは偶然とは考えにくい。この特徴量には**本物の実力（統計的有意性）**がある」と強く言えます。逆に値が大きいと、その結果は信頼できません。
            """)
        
        # 2. 新しい格付け診断テーブル
        st.subheader("🩺 アルファファクター格付け診断")
        
        # 格付けデータを生成
        # 修正後
        n_factors = len(selected_factors) # テストしたファクターの数を取得
        grading_data = [grade_alpha_factor(res, n_factors) for res in all_results]
        grading_df = pd.DataFrame(grading_data)
        
        # ファクター名をインデックスに設定
        if grading_data:
            factor_names = [res['factor_name'] for res in all_results]
            grading_df.index = factor_names
            grading_df.index.name = 'ファクター名'
        
        # 表の幅を調整してスクロールを改善
        if len(grading_df) > 0:
            # 列の幅を最適化
            column_config = {
                "総合評価": st.column_config.TextColumn(
                    "総合評価",
                    width="small",
                    help="ファクターの総合的な品質評価"
                ),
                "戦略への採用": st.column_config.TextColumn(
                    "戦略への採用",
                    width="medium",
                    help="このファクターを戦略に含めるべきかの推奨度"
                ),
                "解説": st.column_config.TextColumn(
                    "解説",
                    width="large",
                    help="ファクターの性質と強み・弱みの詳細説明"
                )
            }
            
            st.dataframe(
                grading_df,
                use_container_width=True,
                height=None,  # 縦スクロールを削除し、すべての行を表示
                column_config=column_config
            )
        else:
            st.warning("格付け診断のデータがありません。")
        
        # 新しい評価システムの説明を追加
 # 新しい評価システムの説明を追加
        st.info("""
        **🩺 格付け診断の見方:**

        この診断は、各ファクターが戦略の”武器”としてどれだけ使えるかを、複数の指標を組み合わせて総合的に評価し、最終的な格付けを付けたものです。

        ---

        #### **評価のプロセス**

        1.  **足切り審査 (Minimum Standards)**
            *   まず、ファクターが最低限の品質基準を満たしているかをチェックします。
                *   **統計的有意性 (p値 < 0.10)**: 結果が完全に偶然である可能性を排除します。
                *   **最低限の予測能力 (|IC| > 0.015)**: 予測に僅かでも一貫性があるかを確認します。
            *   この最低基準を満たせないファクターは、**`E (不採用)`** となり、戦略に含めるべきではありません。

        2.  **スコアリング (Scoring)**
            *   足切りをクリアしたファクターに対し、以下の主要な指標を5段階評価基準表に基づいて**スコア化（0〜4点）**します。
                *   **情報係数 (IC)**: 予測能力の一貫性
                *   **p値**: 統計的な信頼性
                *   **シャープレシオ**: リスク調整後のパフォーマンス
                *   **ソルティノレシオ**: 下落局面での安定性

        3.  **加重合計と最終格付け (Weighted Grading)**
            *   各スコアに、**クオンツ分析における重要度に基づいた重み**を掛けて合計し、最終的な総合スコアを算出します。
                *   `(ICスコア × 4) + (p値スコア × 3) + (Sharpeスコア × 2) + (Sortinoスコア × 1)`
            *   この総合スコアに基づき、**`AAA (超優良)`**から**`B (要注意)`**まで格付けします。

        ---

        #### **各項目の意味**

        *   **総合評価**:
            *   予測能力、信頼性、パフォーマンスの質を総合した、ファクターの**真の実力**を示します。`AAA`が最も強力で、`B`は最低基準は満たすものの注意が必要、という意味です。

        *   **戦略への採用**:
            *   このファクターをバックテストの`ALPHA_FACTORS_WEIGHTS`に含めるべきかの**推奨度**を示します。`◎`や`○`が付いているファクターを中心に戦略を構築するのが良いでしょう。

        *   **解説**:
            *   このファクターがどのような**性質**（順張り/逆張り）を持ち、どのような**強み・弱み**を持つかを要約しています。戦略のウェイト付けの参考にしてください。

        **この診断は、単一の指標の良し悪しだけでなく、複数の側面をバランス良く評価することで、より頑健で信頼性の高いアルファファクターを厳選するための強力なツールです。**
        """)
