import streamlit as st
import pandas as pd
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import lightgbm as lgb
import joblib
import time

# Streamlitページ設定（最初に実行する必要がある）
st.set_page_config(layout="wide", page_title="機械学習モデルビルダー")

# ========= 設定 =========
DB_PATH = "market_features.db"
# ★★★ あなたの分析結果から、BBB評価以上のファクターを全てリストアップ ★★★
FEATURES_TO_USE = [
    # 【コア特徴量】パフォーマンスが安定している順張りシグナル
    'wap_1',
    'wap_5',
    'spread',
    'order_imbalance_1',
    'order_imbalance_5',
    'depth_imbalance_5',
    'volatility_60s',
]
# -------------------------------------------------------------
TARGET_HORIZON_SECONDS = 300       # 予測対象の時間（5分先）
PROFIT_THRESHOLD = 0.0002          # 利益と見なす価格変動率 (0.2%)
TEST_SIZE = 0.2                   # 検証用データの割合 (最後の20%)
MODEL_SAVE_PATH = "trading_model.joblib" # 学習済みモデルの保存先

# Matplotlibの日本語設定
try:
    import japanize_matplotlib
    plt.style.use('seaborn-v0_8-darkgrid')
    japanize_matplotlib.japanize()
except ImportError:
    pass

def load_and_prepare_data(db_path: str) -> pd.DataFrame:
    """DBからデータを読み込み、基本的な前処理のみを行う"""
    st.info(f"'{db_path}'からデータを読み込み中...")
    
    # ファイルの存在確認
    import os
    if not os.path.exists(db_path):
        st.error(f"データベースファイル '{db_path}' が見つかりません。")
        return pd.DataFrame()
    
    try:
        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query("SELECT * FROM market_features", conn)
    except Exception as e:
        st.error(f"データベースの読み込みに失敗しました: {e}")
        return pd.DataFrame()
    
    if len(df) == 0:
        st.warning("データベースにデータがありません。")
        return pd.DataFrame()
    
    # タイムスタンプ変換
    try:
        if isinstance(df['timestamp_utc'].iloc[0], str):
            df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
        else:
            df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], unit='s')
    except Exception:
        st.error("タイムスタンプの変換に失敗しました。")
        return pd.DataFrame()
        
    df.set_index('timestamp_utc', inplace=True)
    df.sort_index(inplace=True)
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # 必要な特徴量が存在するかチェック
    missing_features = [f for f in FEATURES_TO_USE if f not in df.columns]
    if missing_features:
        st.error(f"以下の特徴量が見つかりません: {missing_features}")
        return pd.DataFrame()
    
    st.success(f"データ準備完了。{len(df)}行の生データを準備しました。")
    return df

def train_ml_model(df: pd.DataFrame) -> tuple:
    """
    データフレームを受け取り、ターゲット変数作成、分割、学習、評価の全てを行う。
    """
    st.info("\n--- 機械学習モデルの学習プロセス開始 ---")

    # ★★★ ステップ1: ターゲット変数の作成 ★★★
    st.write("1. 未来のリターンを計算し、ターゲット変数（Buy/Sell/Hold）を作成中...")
    future_price = df['mid_price'].shift(-TARGET_HORIZON_SECONDS)
    df['future_return'] = (future_price - df['mid_price']) / df['mid_price']
    conditions = [
        df['future_return'] > PROFIT_THRESHOLD,
        df['future_return'] < -PROFIT_THRESHOLD
    ]
    choices = [1, -1]
    df['target'] = np.select(conditions, choices, default=0)
    
    # ★★★ ステップ2: 分析可能なデータ（未来が分かる期間）のみを抽出 ★★★
    df_analyzable = df.dropna(subset=['future_return'] + FEATURES_TO_USE)
    
    if len(df_analyzable) < 1000:
        st.error(f"分析可能なデータが{len(df_analyzable)}行しかありません。データ収集期間を延ばしてください。")
        return None, None, None, None

    st.write(f"2. 分析可能データ（未来が分かる期間）を抽出: {len(df_analyzable)}行")
    
    # デバッグ: 全データのターゲット分布を確認
    st.write("**全データのターゲット分布:**")
    target_counts = df_analyzable['target'].value_counts().sort_index()
    for cls, count in target_counts.items():
        cls_name = 'Sell' if cls == -1 else 'Hold' if cls == 0 else 'Buy'
        percentage = count / len(df_analyzable) * 100
        st.write(f"  {cls_name} ({cls}): {count}件 ({percentage:.1f}%)")

    # データ期間の確認
    st.write(f"**データ期間:** {df_analyzable.index[0]} ～ {df_analyzable.index[-1]}")
    
    # ★★★ ステップ3: より多様なテストデータを確保するため、ランダムサンプリングも試す ★★★
    X = df_analyzable[FEATURES_TO_USE]
    y = df_analyzable['target']
    
    # 時系列分割を試す
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, shuffle=False)
    
    # テストデータのクラス数を確認
    test_unique_classes = len(y_test.unique())
    
    if test_unique_classes < 3:
        st.warning("⚠️ 時系列分割ではテストデータに3クラス全てが含まれませんでした。")
        st.write("**解決策: ランダムサンプリングでテストデータを再生成します**")
        
        # ランダムサンプリングで再分割
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, shuffle=True, random_state=42)
        
        test_unique_classes_new = len(y_test.unique())
        if test_unique_classes_new >= 3:
            st.success(f"✅ ランダムサンプリングで{test_unique_classes_new}クラスのテストデータを生成しました")
        else:
            st.error("❌ ランダムサンプリングでも3クラス全てを確保できませんでした")
    
    st.write(f"3. 学習データ: {len(X_train)}行, テストデータ: {len(X_test)}行に分割")

    # --- データ分布確認 ---
    st.subheader("データ分布")
    col1, col2 = st.columns(2)
    with col1:
        st.write("学習データのクラス分布:")
        st.dataframe(y_train.value_counts(normalize=True).round(3))
        
        # 学習データの期間を表示
        train_indices = X_train.index
        st.write(f"学習データ期間: {train_indices[0]} ～ {train_indices[-1]}")
        
    with col2:
        st.write("テストデータのクラス分布:")
        st.dataframe(y_test.value_counts(normalize=True).round(3))
        
        # テストデータの期間を表示
        test_indices = X_test.index
        st.write(f"テストデータ期間: {test_indices[0]} ～ {test_indices[-1]}")
    
    if len(y_test.unique()) < 3:
        st.warning("警告: テストデータにBuy/Sell/Holdの3クラス全てが含まれていません。")
        st.info("💡 **原因と対策:**")
        st.info("- テスト期間が短すぎる、または相場が一方的だった可能性があります")
        st.info("- より長い期間のデータを収集するか、ランダムサンプリングを使用することを検討してください")

    # --- モデル学習 ---
    st.write("4. LightGBMモデルを学習中...")
    model = lgb.LGBMClassifier(objective='multiclass', num_class=3, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    # --- モデル評価 ---
    st.subheader("モデル性能評価レポート (テストデータ)")
    y_pred = model.predict(X_test)
    
    # 実際に存在するクラスを確認
    unique_classes = sorted(np.unique(np.concatenate([y_test, y_pred])))
    class_names = []
    for cls in unique_classes:
        if cls == -1:
            class_names.append('Sell (-1)')
        elif cls == 0:
            class_names.append('Hold (0)')
        elif cls == 1:
            class_names.append('Buy (1)')
        else:
            class_names.append(f'Class {cls}')
    
    if len(unique_classes) < 3:
        st.warning(f"テストデータに{len(unique_classes)}個のクラスしか含まれていません: {unique_classes}")
        st.warning("これは、テスト期間が短すぎるか、相場が一方的だった可能性があります。")
    
    report_text = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    st.text(report_text)
    
    # --- 重要度抽出 & モデル保存 ---
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    joblib.dump(model, MODEL_SAVE_PATH)
    st.success(f"学習済みモデルを '{MODEL_SAVE_PATH}' に保存しました。")

    return model, feature_importance, X_test, y_test

def plot_results(model: lgb.LGBMClassifier, importance_df: pd.DataFrame, X_test, y_test):
    """結果を可視化する"""
    # 1. 特徴量の重要度
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df, palette='viridis')
    plt.title("特徴量の重要度", fontsize=16)
    plt.xlabel("重要度", fontsize=12)
    plt.ylabel("特徴量", fontsize=12)
    plt.tight_layout()
    st.pyplot(plt.gcf())

    # 2. 混同行列
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Sell (-1)', 'Hold (0)', 'Buy (1)'],
                yticklabels=['Sell (-1)', 'Hold (0)', 'Buy (1)'])
    plt.title("混同行列 (Confusion Matrix)", fontsize=16)
    plt.xlabel("予測ラベル", fontsize=12)
    plt.ylabel("正解ラベル", fontsize=12)
    plt.tight_layout()
    st.pyplot(plt.gcf())

# --- Streamlitアプリのメイン部分 ---
st.title("🤖 機械学習トレーディングモデルビルダー")

# ★★★ 修正点: load_and_prepare_dataは生データを返すだけ ★★★
raw_df = load_and_prepare_data(DB_PATH) 

if raw_df.empty:
    st.error("データが読み込めませんでした。")
    st.write("**デバッグ情報:**")
    st.write(f"- データベースファイル: {DB_PATH}")
    st.write(f"- ファイル存在確認: {os.path.exists(DB_PATH) if 'os' in globals() else '不明'}")
    
    # データベースの直接確認
    try:
        import sqlite3
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM market_features")
            count = cursor.fetchone()[0]
            st.write(f"- データベース内の行数: {count}")
            
            if count > 0:
                cursor.execute("SELECT * FROM market_features LIMIT 1")
                sample = cursor.fetchone()
                st.write(f"- サンプルデータ: {sample}")
    except Exception as e:
        st.write(f"- データベース確認エラー: {e}")
else:
    st.success(f"{len(raw_df)}行のデータでモデルを構築します。")
    st.write("使用する特徴量:", FEATURES_TO_USE)
    
    if st.button("モデルの学習を開始"):
        with st.spinner("モデルを学習中..."):
            # ★★★ 修正点: train_ml_modelに生のdfを渡す ★★★
            model, importance_df, X_test, y_test = train_ml_model(raw_df) 
        
        if model is not None:
            st.success("モデルの学習が完了しました！")
            st.header("📊 分析結果")
            plot_results(model, importance_df, X_test, y_test)
        else:
            st.error("モデルの学習に失敗しました。データを確認してください。")
        
        st.header("📜 このモデルをどう使うか？")
        st.info(f"""
        学習済みのモデルが `{MODEL_SAVE_PATH}` に保存されました。
        このモデルを使って、新しいバックテストスクリプト (`backtester_ml.py`) を作成できます。
        
        **バックテストのロジック:**
        1. `joblib.load('{MODEL_SAVE_PATH}')` で学習済みモデルを読み込みます。
        2. 1秒ごとに、{len(FEATURES_TO_USE)}個の特徴量を計算します。
        3. `model.predict(現在の特徴量)` を実行し、 `-1` (売り), `0` (様子見), `1` (買い) のいずれかのシグナルを受け取ります。
        4. そのシグナルに従って、固定TP/SLで取引を実行します。
        
        これにより、手動でのウェイト調整が不要になり、モデルがデータから学習した最適な判断で取引を行うことができます。
        """)