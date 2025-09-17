import pandas as pd
import sqlite3
import numpy as np

# --- 設定 ---
DB_PATH = "market_features.db"

ALPHA_FACTORS_WEIGHTS = {
    'wap_1': -1.5,
    'order_imbalance_1': 1.0,
    'volatility_60s': 1.0,
    'trade_buy_volume': 0.5,
}

def get_latest_alpha_score() -> dict:
    """
    DBから最新データを取得し、総合アルファスコア(-1.0 ~ +1.0)を計算して返す。
    タイムゾーン問題を解決済みのシンプルバージョン。
    """
    print("\n--- Alpha Calculator (v_stable) ---")
    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            # 統計計算のため、過去60秒のデータを取得（1秒間隔なので約60行）
            query = "SELECT * FROM market_features ORDER BY timestamp_utc DESC LIMIT 1800"
            df = pd.read_sql_query(query, conn)

        print(f"DB '{DB_PATH}' から過去60秒のデータを {len(df)} 行読み込みました。")
        
        # 最新データのタイムスタンプを表示
        if len(df) > 0:
            latest_timestamp = df['timestamp_utc'].iloc[0]  # 最新のタイムスタンプ（DESC ORDERなので最初の行）
            oldest_timestamp = df['timestamp_utc'].iloc[-1]  # 最古のタイムスタンプ
            print(f"📅 データ期間: {oldest_timestamp} ～ {latest_timestamp}")
        else:
            print("❌ データが空です")

        if len(df) < 10:
            print("❌ エラー: 計算に必要なデータが不足しています。")
            return {
                'alpha_score': 0.0,
                'n_buy_orders': 3,
                'n_sell_orders': 3,
                'buy_step_pts': 50,
                'sell_step_pts': 50
            }
        
        print(f"✅ データ読み込み完了: {len(df)} 行")

        # アルファ計算に必要な列のみで欠損値チェック
        required_columns = list(ALPHA_FACTORS_WEIGHTS.keys())
        df.dropna(subset=required_columns, inplace=True)

        print(f"📊 dropna後: {len(df)} 行")

        if len(df) < 10: 
            print("❌ エラー: dropna後にデータが不足しています。")
            return {
                'alpha_score': 0.0,
                'n_buy_orders': 3,
                'n_sell_orders': 3,
                'buy_step_pts': 50,
                'sell_step_pts': 50
            }

        vol_percentile = df['volatility_60s'].rank(pct=True).iloc[-1]
        if vol_percentile > 0.8: # フィルターを少し厳しく
            print(f"⚠️ 市場フィルター発動: ボラティリティが高すぎます (上位{vol_percentile:.0%})。")
            return {
                'alpha_score': 0.0,
                'n_buy_orders': 3,
                'n_sell_orders': 3,
                'buy_step_pts': 50,
                'sell_step_pts': 50
            }
        
        print(f"✅ 市場フィルタークリア (ボラティリティ上位{vol_percentile:.0%})。")
        print(f"📊 処理後のデータ行数: {len(df)}")

        # アルファスコア計算のデバッグ情報
        print(f"📊 データ統計:")
        for factor in ['wap_1', 'wap_5', 'spread', 'volatility_60s']:
            if factor in df.columns:
                series = df[factor]
                print(f"  {factor}: 平均={series.mean():.6f}, 標準偏差={series.std():.6f}")

        df['combined_alpha'] = 0.0
        factor_contributions = {}
        
        print(f"🔍 アルファファクター処理開始:")
        for factor, weight in ALPHA_FACTORS_WEIGHTS.items():
            try:
                print(f"  処理中: {factor} (重み={weight})")
                if factor in df.columns and not df[factor].isnull().all():
                    series = df[factor]
                    print(f"    データ存在: はい, データ型={series.dtype}, 長さ={len(series)}")
                    try:
                        std_val = series.std()
                        print(f"    標準偏差={std_val:.6f}")
                    except Exception as std_e:
                        print(f"    標準偏差計算エラー: {std_e}")
                        continue
                    
                    if std_val > 0:  # 標準偏差が0でない場合のみ計算
                        print(f"    z-score計算開始...")
                        z_score = (series - series.mean()) / series.std()
                        print(f"    z-score計算完了, 長さ={len(z_score)}")
                        # 最新の値のz-scoreを使用（最後の行）
                        latest_z_score = z_score.iloc[-1] if len(z_score) > 0 else 0
                        print(f"    最新z-score取得: {latest_z_score:.6f}")
                        print(f"    寄与度計算開始: {latest_z_score:.6f} * {weight}")
                        try:
                            print(f"    寄与度計算: {latest_z_score} * {weight}")
                            contribution = latest_z_score * weight
                            print(f"    寄与度計算完了: {contribution:.6f}")
                        except Exception as contrib_e:
                            print(f"    寄与度計算エラー: {contrib_e}")
                            import traceback
                            traceback.print_exc()
                            continue
                        print(f"    combined_alpha更新前: {df['combined_alpha'].iloc[-1] if len(df) > 0 else 'N/A'}")
                        df['combined_alpha'] += contribution
                        print(f"    combined_alpha更新後: {df['combined_alpha'].iloc[-1] if len(df) > 0 else 'N/A'}")
                        factor_contributions[factor] = contribution
                        print(f"    {factor}: 重み={weight}, 最新z-score={latest_z_score:.6f}, 寄与度={contribution:.6f}")
                    else:
                        print(f"    {factor}: 標準偏差が0のためスキップ")
                else:
                    print(f"    データ存在: いいえ または 全てNaN")
            except Exception as e:
                print(f"    {factor}: エラー発生 - {e}")
                import traceback
                traceback.print_exc()
        
        # 各ファクターの寄与度を合計して最終スコアを計算
        latest_score = sum(factor_contributions.values())
        normalized_score = np.tanh(latest_score / 4.0)
        
        print(f"📈 アルファスコア計算:")
        print(f"  生スコア: {latest_score:.6f}")
        print(f"  正規化スコア: {normalized_score:.6f}")
        
        # アルファスコアに基づいてグリッド設定を決定
        if normalized_score > 0.3:
            n_buy_orders = 5
            n_sell_orders = 2
            buy_step_pts = 30
            sell_step_pts = 70
        elif normalized_score < -0.3:
            n_buy_orders = 2
            n_sell_orders = 5
            buy_step_pts = 70
            sell_step_pts = 30
        else:
            n_buy_orders = 3
            n_sell_orders = 3
            buy_step_pts = 50
            sell_step_pts = 50
        
        print(f"計算された生スコア (平均): {latest_score:.4f}")
        print(f"正規化後の最終スコア: {normalized_score:.4f}")
        print(f"グリッド設定: 買い={n_buy_orders}個(幅{buy_step_pts}pts), 売り={n_sell_orders}個(幅{sell_step_pts}pts)")
        print("------------------------------------")
        
        return {
            'alpha_score': normalized_score,
            'n_buy_orders': n_buy_orders,
            'n_sell_orders': n_sell_orders,
            'buy_step_pts': buy_step_pts,
            'sell_step_pts': sell_step_pts
        }

    except Exception as e:
        import traceback
        print(f"❌ Alpha score calculation中にエラーが発生しました: {e}")
        traceback.print_exc()
        return {
            'alpha_score': 0.0,
            'n_buy_orders': 3,
            'n_sell_orders': 3,
            'buy_step_pts': 50,
            'sell_step_pts': 50
        }

# テスト実行用
if __name__ == "__main__":
    print("=== Alpha Calculator テスト実行 ===")
    result = get_latest_alpha_score()
    print(f"\n最終結果:")
    print(f"  アルファスコア: {result['alpha_score']:.4f}")
    print(f"  グリッド設定: 買い={result['n_buy_orders']}個(幅{result['buy_step_pts']}pts), 売り={result['n_sell_orders']}個(幅{result['sell_step_pts']}pts)")
    print("=== テスト完了 ===")