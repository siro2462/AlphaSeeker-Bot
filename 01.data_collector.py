#!/usr/bin/env python3
"""
Market Feature Collector v2.0
- Binance, OKX, Bybitからリアルタイムデータを収集
- 1秒ごとに集約し、市場の微細構造や約定データから特徴量を計算
- 計算した特徴量を単一のSQLiteテーブルに保存
- 実行するだけでDBファイルを自動生成し、収集を開始
"""

import asyncio
import websockets
import json
import time
import logging
import signal
import sys
import os
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional
from collections import deque
import sqlite3
import numpy as np
import pandas as pd

# ========= 設定 =========
SYMBOL = "BTCUSDT"
LOG_LEVEL = logging.INFO
ORDERBOOK_DEPTH = 20  # 処理する板の深さ
DB_PATH = "market_features.db"  # スクリプトと同じフォルダにDBファイルを作成

# ログディレクトリ作成
os.makedirs('log', exist_ok=True)

# 取引所設定
EXCHANGES = {
    "binance": {
        "ws_url_book": f"wss://stream.binance.com:9443/ws/{SYMBOL.lower()}@depth{ORDERBOOK_DEPTH}@100ms",
        "ws_url_trade": f"wss://stream.binance.com:9443/ws/{SYMBOL.lower()}@trade",
    },
    "okx": {
        "ws_url": "wss://ws.okx.com:8443/ws/v5/public",
        "symbol": "BTC-USDT"
    },
    "bybit": {
        "ws_url": "wss://stream.bybit.com/v5/public/linear",
        "symbol": "BTCUSDT"
    }
}

# ========= ログ設定 =========
logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('log/collector_v2.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """SQLite3データベース管理クラス"""
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.setup_database()

    def setup_database(self):
        """データベースと究極の評価用テーブルを作成"""
        cursor = self.conn.cursor()
        logger.info(f"Initializing database at {self.db_path}...")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS market_features (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL UNIQUE,

                -- 市場ミクロ構造 (Level2 Order Book)
                mid_price REAL,
                spread REAL,
                wap_1 REAL,
                wap_5 REAL,
                order_imbalance_1 REAL,
                order_imbalance_5 REAL,
                depth_imbalance_5 REAL,
                volatility_60s REAL,

                -- 約定データ (Trades)
                trade_volume_sum REAL,
                trade_buy_volume REAL,
                trade_sell_volume REAL,
                trade_count INTEGER,
                volume_imbalance REAL,

                -- 拡張領域 (将来用)
                funding_rate REAL,
                open_interest REAL,
                onchain_exchange_netflow REAL,
                sentiment_news REAL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_market_features_timestamp
            ON market_features (timestamp_utc)
        """)
        self.conn.commit()
        logger.info("Database and 'market_features' table are ready.")

    def insert_market_features(self, feature_row: Dict):
        """計算された特徴量を1行挿入する"""
        try:
            cursor = self.conn.cursor()
            cols = ', '.join(feature_row.keys())
            placeholders = ', '.join('?' * len(feature_row))
            sql = f'INSERT INTO market_features ({cols}) VALUES ({placeholders})'
            cursor.execute(sql, tuple(feature_row.values()))
            self.conn.commit()
        except sqlite3.IntegrityError:
            # UNIQUE制約違反はタイムスタンプの重複。無視してOK。
            pass
        except Exception as e:
            logger.error(f"DB insert error: {e}")

class DataAggregator:
    """1秒ごとにデータを集約し、特徴量を計算してDBに保存するクラス"""
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.trade_queue = asyncio.Queue()
        self.orderbook_queue = asyncio.Queue()
        self.latest_orderbooks: Dict[str, Dict] = {}
        self.mid_price_history = deque(maxlen=60) # 60秒間のボラティリティ計算用

    async def add_trade(self, trade_data: Dict):
        await self.trade_queue.put(trade_data)

    async def add_orderbook(self, exchange: str, orderbook_data: Dict):
        await self.orderbook_queue.put({"exchange": exchange, "data": orderbook_data})

    async def aggregation_loop(self):
        """1秒ごとに特徴量を計算し保存するメインループ"""
        while True:
            start_time = time.time()
            
            # この1秒間のデータを収集
            trades_in_second = []
            while not self.trade_queue.empty():
                trades_in_second.append(self.trade_queue.get_nowait())
            
            while not self.orderbook_queue.empty():
                item = self.orderbook_queue.get_nowait()
                self.latest_orderbooks[item['exchange']] = item['data']

            # 特徴量計算 (Binanceのオーダーブックを優先的に使用)
            main_book = self.latest_orderbooks.get("binance")
            if main_book:
                features = self._calculate_features(main_book, trades_in_second)
                if features:
                    self.db_manager.insert_market_features(features)
                    logger.info(f"Saved features for timestamp {features['timestamp_utc']}")

            # 1秒のサイクルを維持
            elapsed = time.time() - start_time
            await asyncio.sleep(max(0, 1.0 - elapsed))

    def _calculate_features(self, book: Dict, trades: List[Dict]) -> Optional[Dict]:
        """生データから特徴量を計算する"""
        try:
            bids = np.array(book.get('bids', []), dtype=float)
            asks = np.array(book.get('asks', []), dtype=float)
            if bids.shape[0] == 0 or asks.shape[0] == 0 or bids.shape[1] != 2 or asks.shape[1] != 2:
                return None
            
            # --- 市場ミクロ構造 ---
            mid_price = (bids[0, 0] + asks[0, 0]) / 2
            self.mid_price_history.append(mid_price)

            # --- 約定データ ---
            trade_df = pd.DataFrame(trades) if trades else pd.DataFrame()
            trade_volume_sum = trade_df['volume'].sum() if not trade_df.empty else 0
            
            if trade_volume_sum > 0: # 意味のあるデータのみ保存
                book_features = self._calculate_book_features(bids, asks, mid_price)
                trade_features = self._calculate_trade_features(trade_df, trade_volume_sum)
                
                return {
                    "timestamp_utc": datetime.now().isoformat(),
                    **book_features,
                    **trade_features
                }
            return None # 約定がない秒は保存しない
        except Exception as e:
            logger.error(f"Feature calculation error: {e}", exc_info=False)
            return None

    def _calculate_book_features(self, bids: np.ndarray, asks: np.ndarray, mid_price: float) -> Dict:
        """オーダーブックから特徴量を計算"""
        # Top 1 level
        bid_p1, bid_q1 = bids[0, 0], bids[0, 1]
        ask_p1, ask_q1 = asks[0, 0], asks[0, 1]
        
        # Top 5 levels
        bids_5 = bids[:5]
        asks_5 = asks[:5]
        
        bid_vol_5 = np.sum(bids_5[:, 1])
        ask_vol_5 = np.sum(asks_5[:, 1])
        
        # Weighted Average Price (WAP)
        wap_1 = (bid_p1 * ask_q1 + ask_p1 * bid_q1) / (bid_q1 + ask_q1)
        wap_5 = (np.sum(bids_5[:, 0] * asks_5[:, 1]) + np.sum(asks_5[:, 0] * bids_5[:, 1])) / (bid_vol_5 + ask_vol_5)

        # Imbalances
        order_imbalance_1 = (bid_q1 - ask_q1) / (bid_q1 + ask_q1)
        order_imbalance_5 = (bid_vol_5 - ask_vol_5) / (bid_vol_5 + ask_vol_5)
        
        bid_vol_price_5 = np.sum(bids_5[:, 0] * bids_5[:, 1])
        ask_vol_price_5 = np.sum(asks_5[:, 0] * asks_5[:, 1])
        depth_imbalance_5 = (bid_vol_price_5 - ask_vol_price_5) / (bid_vol_price_5 + ask_vol_price_5)

        # Volatility
        volatility_60s = np.std(self.mid_price_history) if len(self.mid_price_history) > 1 else 0.0
        
        return {
            "mid_price": mid_price,
            "spread": ask_p1 - bid_p1,
            "wap_1": wap_1,
            "wap_5": wap_5,
            "order_imbalance_1": order_imbalance_1,
            "order_imbalance_5": order_imbalance_5,
            "depth_imbalance_5": depth_imbalance_5,
            "volatility_60s": volatility_60s
        }

    def _calculate_trade_features(self, trade_df: pd.DataFrame, total_volume: float) -> Dict:
        """約定データから特徴量を計算"""
        if trade_df.empty:
            return {
                "trade_volume_sum": 0, "trade_buy_volume": 0, "trade_sell_volume": 0,
                "trade_count": 0, "volume_imbalance": 0
            }
        
        buy_volume = trade_df[trade_df['side'] == 'buy']['volume'].sum()
        sell_volume = total_volume - buy_volume
        
        return {
            "trade_volume_sum": total_volume,
            "trade_buy_volume": buy_volume,
            "trade_sell_volume": sell_volume,
            "trade_count": len(trade_df),
            "volume_imbalance": (buy_volume - sell_volume) / total_volume
        }


class ExchangeConnector:
    """各取引所へのWebSocket接続を管理するクラス"""
    def __init__(self, exchange_id: str, aggregator: DataAggregator):
        self.exchange_id = exchange_id
        self.config = EXCHANGES[exchange_id]
        self.aggregator = aggregator
        self.logger = logging.getLogger(f"Connector.{exchange_id}")

    async def connect(self):
        """取引所のデータストリームに接続するタスクを開始"""
        if self.exchange_id == "binance":
            await asyncio.gather(
                self._connect_loop(self.config['ws_url_book'], self._parse_binance_book),
                self._connect_loop(self.config['ws_url_trade'], self._parse_binance_trade)
            )
        elif self.exchange_id in ["okx", "bybit"]:
            await self._connect_loop(self.config['ws_url'], self._get_parser())

    async def _connect_loop(self, url: str, parser_func):
        """WebSocket接続と再接続の汎用ループ"""
        reconnect_attempts = 0
        while True:
            try:
                async with websockets.connect(url) as websocket:
                    self.logger.info(f"Connected to {self.exchange_id} at {url}")
                    reconnect_attempts = 0
                    await self._on_connect(websocket)
                    async for message in websocket:
                        await parser_func(json.loads(message))
            except (websockets.exceptions.ConnectionClosedError, ConnectionRefusedError) as e:
                self.logger.warning(f"Connection closed for {self.exchange_id}: {e}")
                reconnect_attempts += 1
                wait_time = min(5 * reconnect_attempts, 60)
                self.logger.info(f"Reconnecting in {wait_time} seconds...")
                await asyncio.sleep(wait_time)
            except Exception as e:
                self.logger.error(f"Unexpected error for {self.exchange_id}: {e}", exc_info=True)
                break

    async def _on_connect(self, websocket):
        """接続成功時の購読メッセージ送信"""
        if self.exchange_id == 'okx':
            subs = {"op": "subscribe", "args": [
                {"channel": "books", "instId": self.config['symbol']},
                {"channel": "trades", "instId": self.config['symbol']}
            ]}
            await websocket.send(json.dumps(subs))
        elif self.exchange_id == 'bybit':
            subs = {"op": "subscribe", "args": [
                f"orderbook.{ORDERBOOK_DEPTH}.{self.config['symbol']}",
                f"publicTrade.{self.config['symbol']}"
            ]}
            await websocket.send(json.dumps(subs))

    def _get_parser(self):
        return {
            "okx": self._parse_okx,
            "bybit": self._parse_bybit
        }[self.exchange_id]

    async def _parse_binance_book(self, data):
        if 'bids' in data and 'asks' in data:
            await self.aggregator.add_orderbook('binance', {'bids': data['bids'], 'asks': data['asks']})

    async def _parse_binance_trade(self, data):
        if 'p' in data:
            await self.aggregator.add_trade({
                'price': float(data['p']),
                'volume': float(data['q']),
                'side': 'sell' if data['m'] else 'buy'
            })

    async def _parse_okx(self, data):
        if 'arg' in data and 'channel' in data['arg']:
            channel = data['arg']['channel']
            if channel == 'books':
                # OKXのbooksチャンネルはsnapshotとupdateの両方がある
                if 'data' in data and len(data['data']) > 0:
                    book = data['data'][0]
                    if 'bids' in book and 'asks' in book:
                        await self.aggregator.add_orderbook('okx', {'bids': book['bids'], 'asks': book['asks']})
            elif channel == 'trades':
                if 'data' in data:
                    for trade in data['data']:
                        await self.aggregator.add_trade({
                            'price': float(trade['px']),
                            'volume': float(trade['sz']),
                            'side': trade['side']
                        })

    async def _parse_bybit(self, data):
        if 'topic' in data:
            if 'orderbook' in data['topic']:
                book = data['data']
                await self.aggregator.add_orderbook('bybit', {'bids': book['b'], 'asks': book['a']})
            elif 'publicTrade' in data['topic']:
                for trade in data['data']:
                    await self.aggregator.add_trade({
                        'price': float(trade['p']),
                        'volume': float(trade['v']),
                        'side': 'Buy' if trade['S'] == 'Buy' else 'sell'
                    })

class CollectorApp:
    """アプリケーション全体を管理するメインクラス"""
    def __init__(self):
        self.db_manager = DatabaseManager(DB_PATH)
        self.aggregator = DataAggregator(self.db_manager)
        self.connectors = [ExchangeConnector(ex_id, self.aggregator) for ex_id in EXCHANGES]
        self.is_running = False

    async def start(self):
        self.is_running = True
        logger.info("Starting Market Feature Collector v2.0...")
        
        tasks = [asyncio.create_task(self.aggregator.aggregation_loop())]
        for connector in self.connectors:
            tasks.append(asyncio.create_task(connector.connect()))
        
        tasks.append(asyncio.create_task(self._print_stats()))

        logger.info(f"Collecting features for {SYMBOL}. DB: {DB_PATH}. Press Ctrl+C to stop.")
        
        try:
            await asyncio.gather(*tasks)
        finally:
            self.stop()
            
    def stop(self):
        self.is_running = False
        logger.info("Collector shutting down.")

    async def _print_stats(self):
        """1分ごとにDBの統計情報を表示"""
        while self.is_running:
            await asyncio.sleep(60)
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    cursor = conn.cursor()
                    current_time = datetime.now().isoformat()
                    one_hour_ago = datetime.now().replace(microsecond=0) - timedelta(hours=1)
                    one_minute_ago = datetime.now().replace(microsecond=0) - timedelta(minutes=1)
                    cursor.execute("SELECT COUNT(*) FROM market_features WHERE timestamp_utc > ?", (one_hour_ago.isoformat(),))
                    count_1h = cursor.fetchone()[0]
                    cursor.execute("SELECT AVG(spread), AVG(trade_volume_sum) FROM market_features WHERE timestamp_utc > ?", (one_minute_ago.isoformat(),))
                    avg_spread, avg_vol = cursor.fetchone()
                    avg_spread_str = f"{avg_spread:.4f}" if avg_spread is not None else "N/A"
                    avg_vol_str = f"{avg_vol:.2f}" if avg_vol is not None else "N/A"
                    logger.info(f"STATS (last 1h): {count_1h} records saved. (last 1m): Avg Spread={avg_spread_str}, Avg Volume/sec={avg_vol_str}")
            except Exception as e:
                logger.error(f"Stats error: {e}")

def handle_shutdown(signame, app):
    logger.warning(f"Received signal {signame}. Shutting down...")
    app.stop()
    # イベントループを安全に停止させる
    loop = asyncio.get_running_loop()
    loop.stop()

async def main():
    app = CollectorApp()
    # Windows環境でのシグナルハンドラを設定
    if sys.platform != 'win32':
        loop = asyncio.get_running_loop()
        for signame in {'SIGINT', 'SIGTERM'}:
            loop.add_signal_handler(getattr(signal, signame), lambda: handle_shutdown(signame, app))
    
    await app.start()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Application stopped by user (Ctrl+C).")
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
    finally:
        logger.info("Collector finished.")