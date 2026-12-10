"""데이터 전처리 스크립트 (ML 피처 생성)"""
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional

# Windows 콘솔 인코딩 설정
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 프로젝트 루트를 Python path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))


MACRO_SYMBOLS = {
    "kospi_return":   "^KS11",
    "kosdaq_return":  "^KQ11",
    "usdkrw_change":  "KRW=X",
    "wti_return":     "CL=F",
    "sp500_return":   "^GSPC",
    "vix":            "^VIX",
}


class DataPreprocessor:
    """데이터 전처리 및 피처 엔지니어링"""

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw" / "historical"
        self.processed_dir = self.data_dir / "processed"
        self.datasets_dir = self.data_dir / "datasets"

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

        self._macro_cache: Optional[pd.DataFrame] = None

    def load_macro_data(self, start_date: str = "2018-01-01") -> pd.DataFrame:
        """yfinance로 글로벌 매크로 지표 다운로드 (파이프라인 실행당 1회 캐시)"""
        if self._macro_cache is not None:
            return self._macro_cache

        cache_path = self.data_dir / "raw" / "macro_data.csv"

        try:
            import yfinance as yf
            end_date = datetime.today().strftime("%Y-%m-%d")
            symbols = list(MACRO_SYMBOLS.values())
            print(f"   Downloading macro data: {symbols}")

            raw = yf.download(symbols, start=start_date, end=end_date,
                              auto_adjust=True, progress=False)

            # MultiIndex → 종목별 Close 추출
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"]
            else:
                close = raw[["Close"]]
                close.columns = symbols

            close.index = pd.to_datetime(close.index)
            close = close.ffill()

            df_macro = pd.DataFrame({"date": close.index})
            df_macro["date"] = pd.to_datetime(df_macro["date"]).dt.tz_localize(None)

            for feat, sym in MACRO_SYMBOLS.items():
                if sym not in close.columns:
                    df_macro[feat] = 0.0
                    continue
                if feat == "vix":
                    df_macro[feat] = close[sym].values
                else:
                    df_macro[feat] = close[sym].pct_change().values

            df_macro = df_macro.fillna(0.0).reset_index(drop=True)
            df_macro.to_csv(cache_path, index=False, encoding="utf-8-sig")
            print(f"   Macro data: {len(df_macro)} trading days → saved to {cache_path.name}")
            self._macro_cache = df_macro
            return df_macro

        except Exception as e:
            print(f"   ⚠️ Failed to download macro data: {e}")
            # 캐시 파일이 있으면 fallback
            if cache_path.exists():
                print(f"   Using cached macro data from {cache_path.name}")
                df = pd.read_csv(cache_path)
                df["date"] = pd.to_datetime(df["date"])
                self._macro_cache = df
                return df
            # 없으면 빈 DataFrame (컬럼은 0으로 채워짐)
            return pd.DataFrame(columns=["date"] + list(MACRO_SYMBOLS.keys()))

    def merge_macro_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """매크로 피처를 주가 DataFrame에 날짜 기준으로 병합 (backward fill)"""
        macro_cols = list(MACRO_SYMBOLS.keys())

        # 컬럼 초기화 (매크로 데이터 없어도 컬럼 존재 보장)
        for col in macro_cols:
            df[col] = 0.0

        macro_df = self.load_macro_data()
        if macro_df.empty:
            return df

        # merge_asof: 주가 날짜에 가장 가까운 이전 매크로 날짜 사용 (look-ahead bias 없음)
        df_sorted = df.copy()
        df_sorted["date"] = pd.to_datetime(df_sorted["date"])
        macro_df["date"] = pd.to_datetime(macro_df["date"])

        merged = pd.merge_asof(
            df_sorted.sort_values("date"),
            macro_df[["date"] + macro_cols].sort_values("date"),
            on="date",
            direction="backward",
        )

        for col in macro_cols:
            if col in merged.columns:
                df[col] = merged[col].fillna(0.0).values

        merged_count = (df["vix"] != 0).sum()
        print(f"   Merged macro features: {merged_count} days with data")
        return df

    def load_stock_data(self, stock_code: str) -> pd.DataFrame:
        """CSV 파일에서 주가 데이터 로드"""
        filename = self.raw_dir / f"{stock_code}_historical.csv"

        if not filename.exists():
            print(f"⚠️  File not found: {filename}")
            return None

        df = pd.read_csv(filename)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        return df

    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """기술적 지표 생성"""
        df = df.copy()

        # 이동평균 (30일 데이터를 고려하여 최대 20일로 제한)
        df["ma5"] = df["close"].rolling(window=5).mean()
        df["ma10"] = df["close"].rolling(window=10).mean()
        df["ma20"] = df["close"].rolling(window=20).mean()

        # RSI (Relative Strength Index)
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["rsi"] = 100 - (100 / (1 + rs))

        # 볼린저 밴드
        df["bb_middle"] = df["close"].rolling(window=20).mean()
        df["bb_std"] = df["close"].rolling(window=20).std()
        df["bb_upper"] = df["bb_middle"] + (df["bb_std"] * 2)
        df["bb_lower"] = df["bb_middle"] - (df["bb_std"] * 2)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]

        # MACD
        ema_12 = df["close"].ewm(span=12, adjust=False).mean()
        ema_26 = df["close"].ewm(span=26, adjust=False).mean()
        df["macd"] = ema_12 - ema_26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_diff"] = df["macd"] - df["macd_signal"]

        # 거래량 이동평균
        df["volume_ma5"] = df["volume"].rolling(window=5).mean()
        df["volume_ma20"] = df["volume"].rolling(window=20).mean()

        # 가격 변화율
        df["price_change_1d"] = df["close"].pct_change(1)
        df["price_change_5d"] = df["close"].pct_change(5)
        df["price_change_20d"] = df["close"].pct_change(20)

        # 거래량 변화율
        df["volume_change"] = df["volume"].pct_change(1)

        # 거래량 비율 (당일 / 20일 평균)
        df["volume_ratio"] = df["volume"] / df["volume_ma20"]

        # OBV (On Balance Volume) 정규화
        obv = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
        df["obv_normalized"] = obv / df["volume_ma20"]

        # MFI (Money Flow Index, 14일)
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        raw_money_flow = typical_price * df["volume"]
        tp_diff = typical_price.diff()
        positive_flow = raw_money_flow.where(tp_diff > 0, 0).rolling(window=14).sum()
        negative_flow = raw_money_flow.where(tp_diff <= 0, 0).rolling(window=14).sum()
        money_ratio = positive_flow / negative_flow.replace(0, np.nan)
        df["mfi"] = 100 - (100 / (1 + money_ratio))

        # 변동성 (표준편차)
        df["volatility_5d"] = df["close"].rolling(window=5).std()
        df["volatility_20d"] = df["close"].rolling(window=20).std()

        # 고가/저가 비율
        df["high_low_ratio"] = df["high"] / df["low"]

        # 종가/시가 비율
        df["close_open_ratio"] = df["close"] / df["open"]

        return df

    def create_target(self, df: pd.DataFrame, days_ahead: int = 1) -> pd.DataFrame:
        """타겟 변수 생성 (단기 1일 + 장기 20거래일)"""
        df = df.copy()

        # 단기: 다음날 종가 (1거래일 후)
        df["target_price"] = df["close"].shift(-1)
        df["target_return"] = (df["target_price"] / df["close"]) - 1
        df["target_direction"] = (df["target_return"] > 0).astype(int)

        # 장기: 20거래일 후 종가 (≈ 1개월) + 수익률
        df["target_price_20d"] = df["close"].shift(-20)
        df["target_return_20d"] = (df["target_price_20d"] / df["close"]) - 1

        return df

    def load_news_sentiment(self, stock_code: str) -> Optional[pd.DataFrame]:
        """DB에서 종목별 뉴스 감성 데이터를 일별로 집계

        Returns:
            날짜별 뉴스 감성 피처 DataFrame:
            - news_sentiment_avg: 당일 평균 감성 점수 (-100~100)
            - news_count: 당일 뉴스 건수
            - news_positive_ratio: 긍정 뉴스 비율 (0~1)
            - news_negative_ratio: 부정 뉴스 비율 (0~1)
        """
        try:
            from dotenv import load_dotenv
            from sqlalchemy import create_engine, text

            load_dotenv()
            db_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/stocksense")
            db_url = db_url.replace("+asyncpg", "")
            engine = create_engine(db_url)

            query = text("""
                SELECT
                    DATE(published_at) as date,
                    AVG(sentiment_score) as news_sentiment_avg,
                    COUNT(*) as news_count,
                    SUM(CASE WHEN sentiment_label = 'positive' THEN 1 ELSE 0 END)::float
                        / COUNT(*) as news_positive_ratio,
                    SUM(CASE WHEN sentiment_label = 'negative' THEN 1 ELSE 0 END)::float
                        / COUNT(*) as news_negative_ratio
                FROM stock_news
                WHERE stock_code = :stock_code
                    AND is_processed = true
                    AND published_at IS NOT NULL
                    AND sentiment_score IS NOT NULL
                GROUP BY DATE(published_at)
                ORDER BY date
            """)

            df = pd.read_sql(query, engine, params={"stock_code": stock_code})

            if df.empty:
                print(f"   No news sentiment data for {stock_code}")
                return None

            df["date"] = pd.to_datetime(df["date"])
            print(f"   Loaded {len(df)} days of news sentiment data")
            return df

        except Exception as e:
            print(f"   ⚠️ Failed to load news sentiment: {e}")
            return None

    def load_financial_data(self, stock_code: str) -> Optional[pd.DataFrame]:
        """DB에서 종목별 재무 데이터 날짜순 조회"""
        try:
            from dotenv import load_dotenv
            from sqlalchemy import create_engine, text

            load_dotenv()
            db_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/stocksense")
            db_url = db_url.replace("+asyncpg", "")
            engine = create_engine(db_url)

            query = text("""
                SELECT date, per, pbr, eps, bps, div_yield, roe,
                       revenue, operating_profit, net_profit
                FROM stock_financials
                WHERE stock_code = :stock_code
                ORDER BY date
            """)

            df = pd.read_sql(query, engine, params={"stock_code": stock_code})

            if df.empty:
                print(f"   No financial data for {stock_code}")
                return None

            df["date"] = pd.to_datetime(df["date"])
            print(f"   Loaded {len(df)} financial records")
            return df

        except Exception as e:
            print(f"   ⚠️ Failed to load financial data: {e}")
            return None

    def merge_financial_features(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        """재무 피처를 기술적 지표 DataFrame에 병합 (look-ahead bias 없이 forward-fill)"""
        financial_cols = ['per', 'pbr', 'eps_normalized', 'div_yield', 'roe']

        # 피처 컬럼 초기화 (재무 데이터 없어도 컬럼 존재 보장)
        for col in financial_cols:
            df[col] = 0.0

        fin_df = self.load_financial_data(stock_code)

        if fin_df is not None and not fin_df.empty:
            # merge_asof: 날짜 기준 backward fill (look-ahead bias 없음)
            df_sorted = df.copy()
            df_sorted['date'] = pd.to_datetime(df_sorted['date'])
            fin_df['date'] = pd.to_datetime(fin_df['date'])

            merged = pd.merge_asof(
                df_sorted.sort_values('date'),
                fin_df[['date', 'per', 'pbr', 'eps', 'div_yield', 'roe']].sort_values('date'),
                on='date',
                direction='backward'
            )

            # EPS 정규화 (eps / close, 무차원 비율)
            if 'eps' in merged.columns and 'close' in merged.columns:
                merged['eps_normalized'] = merged.apply(
                    lambda r: r['eps'] / r['close'] if r['close'] > 0 and pd.notna(r['eps']) and r['eps'] is not None else 0.0,
                    axis=1
                )
            else:
                merged['eps_normalized'] = 0.0

            # 병합 결과를 df에 반영
            for col in ['per', 'pbr', 'div_yield', 'roe', 'eps_normalized']:
                if col in merged.columns:
                    df[col] = merged[col].fillna(0.0).values

            merged_count = (df['per'] != 0).sum()
            print(f"   Merged financial features: {merged_count} days with data")

        return df

    def merge_news_features(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        """뉴스 감성 피처를 기술적 지표 DataFrame에 병합"""
        news_df = self.load_news_sentiment(stock_code)

        # 뉴스 피처 컬럼 초기화 (뉴스 데이터 없어도 컬럼 존재해야 함)
        df["news_sentiment_avg"] = 0.0
        df["news_count"] = 0
        df["news_positive_ratio"] = 0.0
        df["news_negative_ratio"] = 0.0

        if news_df is not None and not news_df.empty:
            # 날짜 기준 LEFT JOIN
            df = df.merge(
                news_df[["date", "news_sentiment_avg", "news_count",
                         "news_positive_ratio", "news_negative_ratio"]],
                on="date",
                how="left",
                suffixes=("_drop", "")
            )

            # 병합으로 인한 중복 컬럼 처리
            drop_cols = [c for c in df.columns if c.endswith("_drop")]
            if drop_cols:
                df = df.drop(columns=drop_cols)

            # 뉴스 없는 날 0으로 채움
            news_cols = ["news_sentiment_avg", "news_count",
                        "news_positive_ratio", "news_negative_ratio"]
            df[news_cols] = df[news_cols].fillna(0)

            merged_count = (df["news_count"] > 0).sum()
            print(f"   Merged news features: {merged_count} days with news data")

        return df

    def preprocess_stock(self, stock_code: str, save: bool = True) -> pd.DataFrame:
        """특정 종목 전처리"""
        print(f"\n📊 Preprocessing {stock_code}...")

        # 1. 데이터 로드
        df = self.load_stock_data(stock_code)
        if df is None:
            return None

        print(f"   Loaded {len(df)} records")

        # 2. 기술적 지표 생성
        df = self.create_technical_indicators(df)
        print(f"   Created technical indicators")

        # 3. 뉴스 감성 피처 병합
        df = self.merge_news_features(df, stock_code)
        print(f"   Merged news sentiment features")

        # 3b. 재무 피처 병합
        df = self.merge_financial_features(df, stock_code)
        print(f"   Merged financial features")

        # 3c. 글로벌 매크로 피처 병합
        df = self.merge_macro_features(df)
        print(f"   Merged macro features")

        # 4. 타겟 생성
        df = self.create_target(df, days_ahead=1)
        print(f"   Created target variables")

        # 5. NaN 제거
        df_clean = df.dropna()
        print(f"   Cleaned data: {len(df_clean)} records (removed {len(df) - len(df_clean)} NaN rows)")

        # 6. 저장
        if save:
            output_file = self.processed_dir / f"{stock_code}_features.csv"
            df_clean.to_csv(output_file, index=False, encoding="utf-8-sig")
            print(f"   💾 Saved to {output_file.name}")

        return df_clean

    def combine_all_stocks(self) -> pd.DataFrame:
        """모든 종목 데이터 결합"""
        print("\n🔗 Combining all stock data...")

        all_files = list(self.processed_dir.glob("*_features.csv"))

        if not all_files:
            print("⚠️  No processed files found. Run preprocessing first.")
            return None

        dfs = []
        for file in all_files:
            df = pd.read_csv(file)
            stock_code = file.stem.replace("_features", "")
            df["stock_code"] = stock_code  # LSTM 종목 경계 구분용
            dfs.append(df)
            print(f"   Loaded {file.name}: {len(df)} records")

        combined = pd.concat(dfs, ignore_index=True)
        print(f"\n✅ Combined {len(all_files)} files: Total {len(combined)} records")

        return combined

    def split_dataset(
        self, df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15
    ):
        """학습/검증/테스트 데이터 분할"""
        print("\n✂️  Splitting dataset...")

        # 시계열 데이터는 "날짜" 기준으로 분할 (shuffle X)
        # combined_df는 종목별 파일을 이어 붙인 것이라 행 순서로 자르면
        # 종목 단위로 잘려 미래 데이터가 학습에 섞인다 → 날짜 분위수로 자른다.
        dates = pd.to_datetime(df["date"])
        unique_dates = np.sort(dates.unique())
        train_cut = unique_dates[int(len(unique_dates) * train_ratio)]
        val_cut = unique_dates[int(len(unique_dates) * (train_ratio + val_ratio))]

        train_df = df[dates < train_cut]
        val_df = df[(dates >= train_cut) & (dates < val_cut)]
        test_df = df[dates >= val_cut]

        print(f"   Train: {len(train_df)} records (~{pd.Timestamp(train_cut).date()})")
        print(f"   Validation: {len(val_df)} records ({pd.Timestamp(train_cut).date()}~{pd.Timestamp(val_cut).date()})")
        print(f"   Test: {len(test_df)} records ({pd.Timestamp(val_cut).date()}~)")

        # 전체 데이터 (daily_train_batch가 자체 날짜 분할에 사용)
        df.to_csv(self.datasets_dir / "all.csv", index=False, encoding="utf-8-sig")
        train_df.to_csv(self.datasets_dir / "train.csv", index=False, encoding="utf-8-sig")
        val_df.to_csv(self.datasets_dir / "validation.csv", index=False, encoding="utf-8-sig")
        test_df.to_csv(self.datasets_dir / "test.csv", index=False, encoding="utf-8-sig")

        print(f"   💾 Saved to {self.datasets_dir}")

        return train_df, val_df, test_df

    def process_all(self):
        """전체 파이프라인 실행"""
        print("\n" + "=" * 50)
        print("🚀 Starting data preprocessing pipeline")
        print("=" * 50)

        # 1. 모든 종목 전처리
        raw_files = list(self.raw_dir.glob("*_historical.csv"))

        if not raw_files:
            print("⚠️  No raw data files found.")
            print("   Please run: python scripts/collect_historical_data.py")
            return

        print(f"\nFound {len(raw_files)} stock files to process\n")

        for file in raw_files:
            stock_code = file.stem.replace("_historical", "")
            self.preprocess_stock(stock_code, save=True)

        # 2. 전체 데이터 결합
        combined_df = self.combine_all_stocks()

        if combined_df is None:
            return

        # 3. 학습/검증/테스트 분할
        self.split_dataset(combined_df)

        print("\n" + "=" * 50)
        print("✅ Data preprocessing completed!")
        print("=" * 50)
        print(f"\n📁 Processed files: {self.processed_dir}")
        print(f"📁 Dataset files: {self.datasets_dir}")


def main():
    import argparse
    from ml.logger import TeeStdout

    parser = argparse.ArgumentParser(description="데이터 전처리 및 피처 생성")
    parser.add_argument("--stock", type=str, help="특정 종목만 처리 (예: 005930)")

    args = parser.parse_args()

    with TeeStdout("preprocess_data"):
        preprocessor = DataPreprocessor()

        if args.stock:
            preprocessor.preprocess_stock(args.stock, save=True)
        else:
            preprocessor.process_all()


if __name__ == "__main__":
    main()
