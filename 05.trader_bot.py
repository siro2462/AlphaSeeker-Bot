import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import MetaTrader5 as mt5
import pandas as pd
import joblib
import psutil
import sqlite3

# --- 設定 ---
DB_PATH = "market_features.db"
MODEL_PATH = "trading_model.joblib"
SYMBOL = "BTCUSD"
LOT_SIZE = 0.1
# バックテストと同じパーセンテージベースの設定
TAKE_PROFIT_PCT = 0.002  # 0.6%（バックテストと同じ）
STOP_LOSS_PCT = 0.003    # 1.2%（バックテストと同じ）
MAGIC_NUMBER = 123456
CHECK_INTERVAL_SEC = 1.0 # 1秒ごとにDBをチェック

# ═════════════════════════ MT5接続ヘルパー ═════════════════════════
def _discover_terminals() -> list[str]:
    """実行中のMT5ターミナルを検出"""
    paths = []
    if psutil:
        for p in psutil.process_iter(attrs=["name", "exe"]):
            if "terminal64.exe" in (p.info.get("name") or "").lower():
                exe = p.info.get("exe") or ""
                if exe and exe not in paths:
                    paths.append(exe)
    return paths

def choose_terminal() -> str | None:
    """MT5ターミナル選択ダイアログ"""
    root = tk.Tk(); root.withdraw()
    win = tk.Toplevel(root); win.title("MT5ターミナル選択"); win.grab_set()

    cols = ("exe", "login", "server", "balance", "currency", "name")
    tree = ttk.Treeview(win, columns=cols, show="headings", height=8)
    for c, w in zip(cols, (340, 80, 170, 100, 70, 150)):
        tree.heading(c, text=c); tree.column(c, width=w, anchor="w")

    for exe in _discover_terminals():
        mt5.initialize(path=exe)
        acc, _ = mt5.account_info(), mt5.terminal_info()
        if acc:
            tree.insert(
                "", tk.END,
                values=(
                    exe, acc.login, acc.server,
                    f"{acc.balance:.2f}", acc.currency, acc.name
                )
            )
        mt5.shutdown()

    tree.grid(row=0, column=0, columnspan=2, padx=6, pady=6)

    sel: dict[str, str | None] = {"path": None}

    def _use() -> None:
        if tree.selection():
            sel["path"] = tree.item(tree.selection()[0], "values")[0]
            win.destroy()

    ttk.Button(win, text="選択", command=_use)\
        .grid(row=1, column=1, pady=(0, 6), padx=6, sticky="e")
    ttk.Button(win, text="キャンセル", command=win.destroy)\
        .grid(row=1, column=0, pady=(0, 6), padx=6, sticky="w")

    win.wait_window(); root.destroy()
    return sel["path"]

class AITraderDBApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Trader - DB Direct Executor")
        self.is_running = False
        self.terminal_path = None
        self.mt5_connected = False
        self.model = None
        self.last_db_timestamp = pd.Timestamp(0) # 最後に処理したDBのタイムスタンプ
        
        self.setup_gui()

    def setup_gui(self):
        frame = ttk.Frame(self.root, padding="10")
        frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # タイトル
        title_label = ttk.Label(frame, text="AI Trader - 自動取引システム", font=("Arial", 14, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 10))
        
        # MT5接続ボタン
        self.btn_select_mt5 = ttk.Button(frame, text="MT5再接続", command=self.select_terminal)
        self.btn_select_mt5.grid(row=1, column=0, pady=5, sticky=(tk.W, tk.E))
        
        # 接続状態表示
        self.connection_label = ttk.Label(frame, text="接続状態: 未接続", foreground="red")
        self.connection_label.grid(row=1, column=1, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # ステータス表示
        self.status_label = ttk.Label(frame, text="ステータス: 待機中", width=60)
        self.status_label.grid(row=2, column=0, columnspan=3, pady=5, sticky=(tk.W, tk.E))
        
        # 取引ボタン
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=10)
        
        self.btn_start = ttk.Button(button_frame, text="執行開始", command=self.start_trading, state=tk.DISABLED)
        self.btn_start.grid(row=0, column=0, padx=(0, 10))
        
        self.btn_stop = ttk.Button(button_frame, text="執行停止", command=self.stop_trading, state=tk.DISABLED)
        self.btn_stop.grid(row=0, column=1)
        
        # 設定情報表示
        info_frame = ttk.LabelFrame(frame, text="取引設定", padding="5")
        info_frame.grid(row=4, column=0, columnspan=3, pady=10, sticky=(tk.W, tk.E))
        
        ttk.Label(info_frame, text=f"シンボル: {SYMBOL}").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(info_frame, text=f"ロットサイズ: {LOT_SIZE}").grid(row=0, column=1, sticky=tk.W, padx=(20, 0))
        ttk.Label(info_frame, text=f"TP/SL: {TAKE_PROFIT_PCT*100:.1f}%/{STOP_LOSS_PCT*100:.1f}%").grid(row=1, column=0, sticky=tk.W)
        ttk.Label(info_frame, text=f"チェック間隔: {CHECK_INTERVAL_SEC}秒").grid(row=1, column=1, sticky=tk.W, padx=(20, 0))
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def update_status(self, message):
        self.status_label.config(text=f"ステータス: {message}")
        self.root.update_idletasks()
        
    def update_connection_status(self, connected, account_info=None):
        """接続状態を更新"""
        if connected and account_info:
            self.connection_label.config(text=f"接続状態: 接続済み (口座: {account_info.login})", foreground="green")
        elif connected:
            self.connection_label.config(text="接続状態: 接続済み", foreground="green")
        else:
            self.connection_label.config(text="接続状態: 未接続", foreground="red")
        self.root.update_idletasks()
        
        
    def start_trading(self):
        global SYMBOL
        
        self.update_status("AIモデルを読み込み中...")
        try:
            self.model = joblib.load(MODEL_PATH)
        except FileNotFoundError:
            messagebox.showerror("エラー", f"モデルファイル '{MODEL_PATH}' が見つかりません。")
            return
        
        # シンボルを選択（複数の候補を試行）
        symbol_candidates = [SYMBOL, "BTCUSDm", "BTCUSD#", "BTCUSD.", "BTCUSD-"]
        selected_symbol = None
        
        for symbol in symbol_candidates:
            if mt5.symbol_select(symbol, True):
                selected_symbol = symbol
                print(f"シンボル '{symbol}' を選択しました")
                break
        
        if selected_symbol is None:
            messagebox.showerror("エラー", f"BTCUSD系のシンボルが見つかりません。利用可能なシンボルを確認してください。")
            return
        
        # グローバル変数を更新
        SYMBOL = selected_symbol
        
        # シンボル情報を確認
        symbol_info = mt5.symbol_info(SYMBOL)
        if symbol_info is None:
            messagebox.showerror("エラー", f"シンボル '{SYMBOL}' の情報を取得できません。")
            return
            
        print(f"選択されたシンボル: {SYMBOL}")
        print(f"シンボル情報: {symbol_info.name}, 取引モード: {symbol_info.trade_mode}")
        print(f"フィリングモード: {symbol_info.filling_mode}")

        self.is_running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        
        self.trading_thread = threading.Thread(target=self.trading_loop, daemon=True)
        self.trading_thread.start()
        self.update_status("データベースの監視を開始しました。")

    def trading_loop(self):
        """DBを監視し、最新データでAIの判断を仰ぎ、注文を執行する"""
        while self.is_running:
            start_time = time.time()
            try:
                # 1. DBから最新の行を取得
                latest_features = self.get_latest_features_from_db()
                
                if latest_features is not None:
                    # 2. 新しいデータがあるかタイムスタンプで確認
                    if latest_features.name > self.last_db_timestamp:
                        self.last_db_timestamp = latest_features.name
                        
                        # 3. AIに判断を仰ぐ
                        feature_vector = pd.DataFrame([latest_features], columns=self.model.feature_name_)
                        signal = self.model.predict(feature_vector)[0]
                        
                        timestamp_str = self.last_db_timestamp.strftime('%H:%M:%S')
                        self.update_status(f"最新データ({timestamp_str})で予測 -> AIシグナル: {signal}")
                        
                        # 4. 発注ロジック
                        if not self.get_my_positions():
                            if signal == 1:
                                self.open_position('buy')
                            elif signal == -1:
                                self.open_position('sell')

            except Exception as e:
                print(f"取引ループでエラー: {e}")

            time.sleep(max(0, CHECK_INTERVAL_SEC - (time.time() - start_time)))

    def get_latest_features_from_db(self) -> pd.Series | None:
        """DBに接続し、最後の1行を取得する"""
        try:
            with sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True) as conn: # 読み取り専用で接続
                # モデルが必要とする特徴量だけを選択
                cols = ', '.join(self.model.feature_name_)
                query = f"SELECT timestamp_utc, {cols} FROM market_features ORDER BY timestamp_utc DESC LIMIT 1"
                df = pd.read_sql_query(query, conn, index_col='timestamp_utc', parse_dates=['timestamp_utc'])
            
            if not df.empty:
                return df.iloc[0]
        except sqlite3.OperationalError as e:
            # DBが書き込み中などでロックされている場合は少し待つ
            if "database is locked" in str(e):
                time.sleep(0.1)
            else:
                print(f"DB読み込みエラー: {e}")
        except Exception as e:
            print(f"DB読み込みエラー: {e}")
            
        return None

    # --- (以下、MT5接続、GUI、発注、ポジション管理の関数は前回のコードと同じ) ---
    def on_closing(self):
        if self.is_running:
            self.stop_trading()
        self.root.destroy()

    def select_terminal(self):
        if self.connect_mt5():
            self.btn_start.config(state=tk.NORMAL)
            self.btn_select_mt5.config(state=tk.DISABLED)

    def connect_mt5(self):
        # まずターミナルを選択
        if not self.terminal_path:
            self.update_status("MT5ターミナルを選択中...")
            self.terminal_path = choose_terminal()
            if not self.terminal_path:
                self.update_status("ターミナルが選択されませんでした")
                return False
        
        self.update_status("MT5に接続中...")
        if not mt5.initialize(path=self.terminal_path):
            error = mt5.last_error()
            messagebox.showerror("MT5接続エラー", f"initialize() failed, error code = {error[0]}, {error[1]}")
            self.mt5_connected = False
            self.update_connection_status(False)
            return False
        
        # シンボルを選択（chishiki.pyと同じ方法）
        if not mt5.symbol_select(SYMBOL, True):
            messagebox.showerror("シンボルエラー", f"シンボル '{SYMBOL}' を選択できません")
            self.mt5_connected = False
            self.update_connection_status(False)
            return False
            
        account_info = mt5.account_info()
        if account_info is None:
            messagebox.showerror("MT5接続エラー", "アカウント情報の取得に失敗。")
            self.mt5_connected = False
            self.update_connection_status(False)
            return False
        self.mt5_connected = True
        self.update_connection_status(True, account_info)
        self.update_status(f"MT5接続成功 (口座: {account_info.login}, シンボル: {SYMBOL})")
        return True

    def stop_trading(self):
        if self.is_running:
            if messagebox.askyesno("確認", "本当に執行を停止しますか？\n（保有ポジションは全て決済されます）"):
                self.is_running = False
                time.sleep(CHECK_INTERVAL_SEC * 1.5)
                self.close_all_positions()
                if self.mt5_connected:
                    mt5.shutdown()
                    self.mt5_connected = False
                    self.update_connection_status(False)
                self.btn_start.config(state=tk.NORMAL)
                self.btn_stop.config(state=tk.DISABLED)
                self.update_status("執行停止完了。MT5から切断しました。")

    def open_position(self, order_type_str):
        # シンボル情報を取得
        symbol_info = mt5.symbol_info(SYMBOL)
        if symbol_info is None:
            self.update_status(f"シンボル '{SYMBOL}' の情報を取得できません")
            return
            
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None:
            self.update_status(f"シンボル '{SYMBOL}' のティック情報を取得できません")
            return
            
        point = symbol_info.point
        
        # 適切なフィリングモードを選択
        filling_mode = self.get_filling_mode(SYMBOL)
        if filling_mode is None:
            self.update_status(f"シンボル '{SYMBOL}' のフィリングモードを取得できません")
            return
        
        # ロットサイズの妥当性をチェック
        if LOT_SIZE <= 0:
            self.update_status(f"無効なロットサイズ: {LOT_SIZE}")
            return
            
        # 最小ロットサイズをチェック
        min_lot = symbol_info.volume_min
        max_lot = symbol_info.volume_max
        lot_step = symbol_info.volume_step
        
        print(f"ロット情報: 最小={min_lot}, 最大={max_lot}, ステップ={lot_step}")
        
        if LOT_SIZE < min_lot:
            self.update_status(f"ロットサイズが小さすぎます。最小: {min_lot}")
            return
        if LOT_SIZE > max_lot:
            self.update_status(f"ロットサイズが大きすぎます。最大: {max_lot}")
            return
        
        # 最小価格変動（tick size）を取得
        tick_size = symbol_info.trade_tick_size
        price_digits = symbol_info.digits
        
        # BTCUSDの場合は明示的に2桁に固定（より確実）
        if SYMBOL.upper().startswith('BTC'):
            price_digits = 2
            print(f"BTCシンボルのため価格精度を2桁に固定")
        
        print(f"最小価格変動: {tick_size}")
        print(f"価格精度: {price_digits}桁")
        
        # 価格を設定（即座に丸める）
        if order_type_str == 'buy':
            price = round(tick.ask, price_digits)
            order_type_mt5 = mt5.ORDER_TYPE_BUY
        elif order_type_str == 'sell':
            price = round(tick.bid, price_digits)
            order_type_mt5 = mt5.ORDER_TYPE_SELL
        else: 
            return
        
        # chishiki.pyの方法を参考に、より単純な価格計算
        point = symbol_info.point
        
        # SLとTPを計算（pips単位で計算）
        print(f"=== SL/TP計算開始 ===")
        print(f"エントリー価格: {price}")
        print(f"STOP_LOSS_PCT: {STOP_LOSS_PCT*100:.1f}%")
        print(f"TAKE_PROFIT_PCT: {TAKE_PROFIT_PCT*100:.1f}%")
        
        if order_type_str == 'buy':
            sl = price * (1 - STOP_LOSS_PCT)
            tp = price * (1 + TAKE_PROFIT_PCT)
            print(f"BUY計算: SL = {price} * (1 - {STOP_LOSS_PCT}) = {sl}")
            print(f"BUY計算: TP = {price} * (1 + {TAKE_PROFIT_PCT}) = {tp}")
        else:  # sell - SLは価格より高く、TPは価格より低く
            sl = price * (1 + STOP_LOSS_PCT)
            tp = price * (1 - TAKE_PROFIT_PCT)
            print(f"SELL計算: SL = {price} * (1 + {STOP_LOSS_PCT}) = {sl}")
            print(f"SELL計算: TP = {price} * (1 - {TAKE_PROFIT_PCT}) = {tp}")
        
        # 価格を適切な精度で丸める
        sl = round(sl, price_digits)
        tp = round(tp, price_digits)
        print(f"丸め後: SL = {sl}, TP = {tp}")
        
        # 関係性の最終確認
        if order_type_str == 'buy':
            if not (tp > price > sl):
                print(f"⚠️  BUY関係性エラー: TP({tp}) > 価格({price}) > SL({sl}) = {tp > price > sl}")
        else:
            if not (sl > price > tp):
                print(f"⚠️  SELL関係性エラー: SL({sl}) > 価格({price}) > TP({tp}) = {sl > price > tp}")
        
        print(f"価格設定: 現在価格={price}, SL={sl}, TP={tp}")
        print(f"最終価格精度: {price_digits}桁")
        
        # 価格の妥当性をチェック
        if price <= 0:
            self.update_status(f"無効な価格: {price}")
            return
        
        # 最小距離をチェック（BTCUSD用に調整）
        min_stop_level = symbol_info.trade_stops_level * point
        print(f"最小ストップレベル: {min_stop_level}")
        
        # BTCUSDの場合は最小距離を強制的に設定（ブローカーが要求する可能性）
        if min_stop_level == 0.0:
            # BTCUSDの場合は最低でも10ドル（1000pips）の距離を確保
            min_stop_level = 10.0
            print(f"最小ストップレベルを10.0に調整（BTCUSD用）")
        
        # SLとTPの妥当性をチェック
        if order_type_str == 'buy':
            # BUYの場合: SL < 価格 < TP でなければならない
            if sl >= price:
                self.update_status(f"無効なSL: {sl} >= {price} (BUYの場合、SLは現在価格より低くする必要があります)")
                return
            if tp <= price:
                self.update_status(f"無効なTP: {tp} <= {price} (BUYの場合、TPは現在価格より高くする必要があります)")
                return
            # 最小距離チェック
            if price - sl < min_stop_level:
                sl = price - min_stop_level
                sl = round(sl, price_digits)
                print(f"SLを最小距離に調整: {sl}")
            if tp - price < min_stop_level:
                tp = price + min_stop_level
                tp = round(tp, price_digits)
                print(f"TPを最小距離に調整: {tp}")
        elif order_type_str == 'sell':
            # SELLの場合: SL > 価格 > TP でなければならない
            if sl <= price:
                self.update_status(f"無効なSL: {sl} <= {price} (SELLの場合、SLは現在価格より高くする必要があります)")
                return
            if tp >= price:
                self.update_status(f"無効なTP: {tp} >= {price} (SELLの場合、TPは現在価格より低くする必要があります)")
                return
            # 最小距離チェック
            if sl - price < min_stop_level:
                sl = price + min_stop_level
                sl = round(sl, price_digits)
                print(f"SLを最小距離に調整: {sl}")
            if price - tp < min_stop_level:
                tp = price - min_stop_level
                tp = round(tp, price_digits)
                print(f"TPを最小距離に調整: {tp}")
        
        # 最新tickを再取得（より厳密に検証するため）
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None:
            self.update_status(f"シンボル '{SYMBOL}' のティック情報を取得できません")
            return

        # symbol info 再取得
        symbol_info = mt5.symbol_info(SYMBOL)
        price_digits = symbol_info.digits
        point = symbol_info.point

        # ブローカーの要求する最小ストップ距離（points -> price）
        trade_stops_level_points = int(symbol_info.trade_stops_level) if symbol_info.trade_stops_level is not None else 0
        if trade_stops_level_points > 0:
            min_stop_price = trade_stops_level_points * point
        else:
            # フォールバック（経験則）: BTCなら少し大きめに確保（例: 1000 points = 10.0）
            fallback_points = 1000
            min_stop_price = fallback_points * point
            print(f"trade_stops_level が0のため fallback_points={fallback_points} を使用 (min_stop_price={min_stop_price})")

        print(f"最小ストップレベル (price単位): {min_stop_price}")

        # SL/TP の初期計算（entry price を基準、パーセンテージベース）
        if order_type_str == 'buy':
            sl = price * (1 - STOP_LOSS_PCT)
            tp = price * (1 + TAKE_PROFIT_PCT)
        else:
            sl = price * (1 + STOP_LOSS_PCT)
            tp = price * (1 - TAKE_PROFIT_PCT)

        # 丸め
        sl = round(sl, price_digits)
        tp = round(tp, price_digits)

        # ブローカーの基準に合わせた検証（tick を基準に）
        if order_type_str == 'buy':
            # BUY: SL は現在の bid より十分低く、TP は ask より十分高く
            if not (sl < tick.bid and tp > tick.ask):
                print("初期SL/TPがtick基準で不適合。調整します。")
            # 距離チェック
            if (tick.bid - sl) < min_stop_price:
                sl = round(tick.bid - min_stop_price, price_digits)
                print(f"SLを最小距離に調整: {sl}")
            if (tp - tick.ask) < min_stop_price:
                tp = round(tick.ask + min_stop_price, price_digits)
                print(f"TPを最小距離に調整: {tp}")

            # 最終関係性確認
            if not (tp > price > sl):
                print(f"BUY関係性が不正: TP({tp}) > price({price}) > SL({sl}) -> False")
        else:
            # SELL: SL は ask より十分高く、TP は bid より十分低く
            if not (sl > tick.ask and tp < tick.bid):
                print("初期SL/TPがtick基準で不適合。調整します。")
            # 距離チェック
            if (sl - tick.ask) < min_stop_price:
                sl = round(tick.ask + min_stop_price, price_digits)
                print(f"SLを最小距離に調整: {sl}")
            if (tick.bid - tp) < min_stop_price:
                tp = round(tick.bid - min_stop_price, price_digits)
                print(f"TPを最小距離に調整: {tp}")

            if not (sl > price > tp):
                print(f"SELL関係性が不正: SL({sl}) > price({price}) > TP({tp}) -> False")

        print(f"最終SL={sl}, TP={tp} (price_digits={price_digits})")

        # リクエスト作成（まずは成行 + SL/TP を同時送信で試す）
        request_with_sltp = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": LOT_SIZE,
            "type": order_type_mt5,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 100,
            "magic": MAGIC_NUMBER,
            "comment": "AI_Trader_DB_Direct",
            "type_time": mt5.ORDER_TIME_GTC,
        }

        print("成行注文（SL/TP同時）を試行します")
        result = mt5.order_send(request_with_sltp)
        print(f"発注結果: retcode={result.retcode}, comment={result.comment}")

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.update_status(f"{order_type_str.upper()} ポジションをオープン @ {price} (SL/TP 同時設定成功)")
            return

        # 同時送信が失敗した場合は成行単独で開いてから SL/TP を設定（再チェック）
        print("同時送信が失敗したため、成行単独で開き後付けを試します（詳細エラーを確認）")
        error_info = mt5.last_error()
        print(f"詳細エラー情報: {error_info}")
        # 成行単独
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": LOT_SIZE,
            "type": order_type_mt5,
            "price": price,
            "deviation": 100,
            "magic": MAGIC_NUMBER,
            "comment": "AI_Trader_DB_Direct",
            "type_time": mt5.ORDER_TIME_GTC,
        }
        res2 = mt5.order_send(request)
        print(f"成行 (SL/TPなし) 発注結果: retcode={res2.retcode}, comment={res2.comment}")
        if res2.retcode != mt5.TRADE_RETCODE_DONE:
            self.update_status(f"発注失敗: {res2.comment} (コード: {res2.retcode})")
            return

        # 少し待ってポジションを取得し、現在のtickで再計算してSL/TP設定
        time.sleep(0.5)
        positions = mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER)
        if not positions:
            self.update_status("発注は通ったがポジションが見つかりません")
            return
        latest_pos = positions[-1]
        entry_price = latest_pos.price_open
        pos_type = latest_pos.type

        # 再取得 tick
        tick2 = mt5.symbol_info_tick(SYMBOL)
        if tick2 is None:
            tick2 = tick

        # 再計算（tick2基準で distance を満たすように調整）
        if pos_type == mt5.POSITION_TYPE_BUY:
            if (tick2.bid - sl) < min_stop_price:
                sl = round(tick2.bid - min_stop_price, price_digits)
            if (tp - tick2.ask) < min_stop_price:
                tp = round(tick2.ask + min_stop_price, price_digits)
        else:
            if (sl - tick2.ask) < min_stop_price:
                sl = round(tick2.ask + min_stop_price, price_digits)
            if (tick2.bid - tp) < min_stop_price:
                tp = round(tick2.bid - min_stop_price, price_digits)

        # 最終 request（SL/TP設定）
        sltp_request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": SYMBOL,
            "position": latest_pos.ticket,
            "sl": sl,
            "tp": tp,
            "deviation": 100
        }
        print(f"最終的なSL/TP設定リクエスト: {sltp_request}")
        sltp_result = mt5.order_send(sltp_request)
        print(f"SL/TP設定結果: retcode={sltp_result.retcode}, comment={sltp_result.comment}")

        if sltp_result.retcode != mt5.TRADE_RETCODE_DONE:
            print("SL/TP設定失敗（後付け）。最終エラー情報を表示します。")
            print(mt5.last_error())
            self.update_status(f"SL/TP設定失敗: {sltp_result.comment}")
        else:
            self.update_status(f"ポジション開設成功、SL={sl}, TP={tp}")
    
    def get_filling_mode(self, symbol):
        """シンボルの適切なフィリングモードを取得"""
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"シンボル '{symbol}' の情報を取得できません")
            return None
            
        # シンボルの取引モードを確認
        if symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
            print(f"シンボル '{symbol}' の取引が無効です")
            return None
        
        # デバッグ情報を出力
        print(f"シンボル '{symbol}' のフィリングモード: {symbol_info.filling_mode}")
        print(f"MT5定数値:")
        print(f"  ORDER_FILLING_FOK: {mt5.ORDER_FILLING_FOK}")
        print(f"  ORDER_FILLING_IOC: {mt5.ORDER_FILLING_IOC}")
        print(f"  ORDER_FILLING_RETURN: {mt5.ORDER_FILLING_RETURN}")
        print(f"利用可能なフィリングモード:")
        print(f"  FOK: {bool(symbol_info.filling_mode & mt5.ORDER_FILLING_FOK)}")
        print(f"  IOC: {bool(symbol_info.filling_mode & mt5.ORDER_FILLING_IOC)}")
        print(f"  RETURN: {bool(symbol_info.filling_mode & mt5.ORDER_FILLING_RETURN)}")
            
        # フィリングモードの優先順位で試行
        filling_modes = [
            mt5.ORDER_FILLING_FOK,  # Fill or Kill
            mt5.ORDER_FILLING_IOC,  # Immediate or Cancel
            mt5.ORDER_FILLING_RETURN,  # Return
        ]
        
        for mode in filling_modes:
            if symbol_info.filling_mode & mode:
                mode_name = "FOK" if mode == mt5.ORDER_FILLING_FOK else "IOC" if mode == mt5.ORDER_FILLING_IOC else "RETURN"
                print(f"選択されたフィリングモード: {mode_name}")
                return mode
        
        # どのモードもサポートされていない場合は、デフォルトでFOKを試行
        print("サポートされているフィリングモードが見つからないため、FOKを試行します")
        return mt5.ORDER_FILLING_FOK

    def get_my_positions(self):
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions is None: return []
        return [p for p in positions if p.magic == MAGIC_NUMBER]
        
    def close_all_positions(self):
        for pos in self.get_my_positions():
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                continue
                
            price = tick.bid if pos.type == mt5.POSITION_TYPE_BUY else tick.ask
            
            request = {
                "action": mt5.TRADE_ACTION_DEAL, 
                "symbol": SYMBOL, 
                "volume": pos.volume,
                "type": mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                "position": pos.ticket, 
                "price": price, 
                "magic": MAGIC_NUMBER,
                "comment": "AI_Trader_Close",
            }
            result = mt5.order_send(request)
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                print(f"ポジション決済失敗: {result.comment} (コード: {result.retcode})")


# (メインの実行部分も変更なし)
if __name__ == '__main__':
    root = tk.Tk()
    app = AITraderDBApp(root)
    root.mainloop()