"""
일배치 모델 학습 스크립트

매일 실행하여:
1. 최신 데이터 수집
2. 전처리 및 피처 생성
3. XGBoost / LSTM 모델 학습 (둘 다 수익률 타겟, 날짜 기준 학습/테스트 분할)
4. 성능 평가 (수익률 R², MAE, 방향 적중률)
5. DB에 학습 이력 저장
6. 현재 활성 모델을 같은 테스트 기간으로 재평가해 더 나으면 활성화

Usage:
    python ml/daily_train_batch.py
    python ml/daily_train_batch.py --activate-anyway  # 성능 무관하게 활성화
"""
import sys
import os
import io
import json
import pickle
import time
import tempfile
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Windows 콘솔 인코딩 설정
if sys.platform == "win32":
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 프로젝트 루트를 Python path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.models.ml_model import ModelTrainingHistory

from ml.logger import get_logger
logger = get_logger("daily_train_batch")

# LSTM 윈도우 크기
LSTM_WINDOW_SIZE = 20

# 테스트 기간 비율 (전체 거래일 중 마지막 20%)
TEST_RATIO = 0.2

# 기존 활성 모델이 없을 때 새 모델 활성화에 필요한 최소 방향 적중률
MIN_DIRECTION_ACC = 0.5

# 새 모델의 MAE가 기존 모델보다 이 배수 이상 나쁘면 방향 적중률이 같거나 높아도 활성화하지 않음
MAX_MAE_RATIO = 1.1


class DailyModelTrainer:
    """일배치 모델 학습기 (XGBoost + LSTM)"""

    def __init__(self, data_dir: str = "./data", model_dir: str = "./models"):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # 로그 디렉토리 생성
        Path("logs").mkdir(exist_ok=True)

        # DB 연결
        settings = get_settings()
        # async URL을 sync URL로 변환
        db_url = settings.database_url.replace("+asyncpg", "")
        self.engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.engine)

        # 피처 컬럼 정의 (24개 기술적+뉴스 + 5개 재무 + 6개 매크로 = 35개)
        self.feature_columns = [
            'open', 'high', 'low', 'close', 'volume',
            'ma5', 'ma10', 'ma20', 'rsi',
            'bb_upper', 'bb_middle', 'bb_lower',
            'macd', 'macd_signal', 'macd_diff',
            'price_change_1d', 'volume_change',
            'volume_ratio', 'obv_normalized', 'mfi',
            'news_sentiment_avg', 'news_count',
            'news_positive_ratio', 'news_negative_ratio',
            'per', 'pbr', 'eps_normalized', 'div_yield', 'roe',
            # 글로벌 매크로 지표 (6개)
            'kospi_return', 'kosdaq_return', 'usdkrw_change',
            'wti_return', 'sp500_return', 'vix',
        ]

        # XGBoost 하이퍼파라미터
        self.xgb_hyperparameters = {
            'n_estimators': 200,
            'learning_rate': 0.05,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }

        # LSTM 하이퍼파라미터
        self.lstm_hyperparameters = {
            'window_size': LSTM_WINDOW_SIZE,
            'lstm_units_1': 64,
            'lstm_units_2': 32,
            'dropout': 0.2,
            'dense_units': 16,
            'epochs': 100,
            'batch_size': 32,
            'patience': 10
        }


    def load_training_data(self) -> Optional[pd.DataFrame]:
        """학습 데이터 로드 (전체 기간). 학습/테스트 분할은 horizon별로 날짜 기준 수행"""
        ds = self.data_dir / "datasets"
        all_path = ds / "all.csv"

        if all_path.exists():
            df = pd.read_csv(all_path)
        else:
            parts = [ds / f"{n}.csv" for n in ("train", "validation", "test")]
            parts = [p for p in parts if p.exists()]
            if not parts:
                logger.error(f"학습 데이터 파일이 없습니다: {ds}")
                logger.info("먼저 preprocess_data.py를 실행하세요.")
                return None
            logger.warning("all.csv 없음 — train/validation/test.csv를 합쳐 사용")
            df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)

        if 'date' not in df.columns or 'stock_code' not in df.columns:
            logger.error("date/stock_code 컬럼이 없습니다 — preprocess_data.py를 다시 실행하세요")
            return None

        df['stock_code'] = df['stock_code'].astype(str).str.zfill(6)
        df['date'] = pd.to_datetime(df['date'])
        # 종목별 시계열 순서 보장 (LSTM 윈도우 생성 전제)
        df = (df.drop_duplicates(subset=['stock_code', 'date'])
                .sort_values(['stock_code', 'date'])
                .reset_index(drop=True))

        logger.info(f"학습 데이터 로드 완료: {len(df)} 레코드, {df['stock_code'].nunique()}종목, "
                    f"{df['date'].min().date()} ~ {df['date'].max().date()}")
        return df

    def time_split(self, df_h: pd.DataFrame, horizon_days: int) -> Tuple[np.ndarray, np.ndarray, pd.Timestamp]:
        """날짜 기준 학습/테스트 분할

        - 테스트: 전체 거래일 중 마지막 TEST_RATIO 구간 (모든 종목 공통)
        - 학습: cutoff 이전이면서 타겟(horizon일 후 종가)이 테스트 기간에 걸치지 않는 날짜만
          (embargo — 장기 20d 타겟이 테스트 기간 가격을 미리 보는 누수 방지)
        """
        dates = df_h['date'].to_numpy()
        unique_dates = np.sort(np.unique(dates))
        cut_idx = int(len(unique_dates) * (1 - TEST_RATIO))
        cutoff = unique_dates[cut_idx]
        train_end = unique_dates[max(cut_idx - horizon_days, 0)]

        train_mask = dates < train_end
        test_mask = dates >= cutoff
        return train_mask, test_mask, pd.Timestamp(cutoff)

    @staticmethod
    def return_metrics(y_true, y_pred) -> Dict:
        """수익률 예측 평가 지표"""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return {
            'r2': float(r2_score(y_true, y_pred)),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            # 가격 기준 MAPE: |예측가 - 실제가| / 실제가 = |pred - true| / (1 + true)
            'mape': float(np.mean(np.abs(y_pred - y_true) / np.abs(1.0 + y_true)) * 100),
            # 방향 적중률 (evaluate_predictions.py와 같은 기준: 상승 여부 일치)
            'direction_acc': float(np.mean((y_pred > 0) == (y_true > 0))),
        }

    def prepare_features(self, df: pd.DataFrame, target_col: str = 'target_return') -> Tuple[pd.DataFrame, pd.Series]:
        """피처와 타겟 분리"""
        # 사용 가능한 피처만 선택
        available_features = [col for col in self.feature_columns if col in df.columns]

        if len(available_features) < len(self.feature_columns):
            missing = set(self.feature_columns) - set(available_features)
            logger.warning(f"누락된 피처: {missing}")

        # 타겟 컬럼이 없으면 에러
        if target_col not in df.columns:
            raise ValueError(f"타겟 컬럼 없음: {target_col}")

        # 타겟 NaN인 행 제거 (shift로 생긴 꼬리 부분)
        # reset_index: dropna로 생긴 label 인덱스 구멍을 없애야
        # train_lstm의 groupby 시 numpy positional indexing이 올바르게 동작함
        df_clean = df.dropna(subset=[target_col]).reset_index(drop=True)

        X = df_clean[available_features].copy()
        y = df_clean[target_col]

        # inf/NaN 클리닝 (분모 0 등으로 발생한 이상값 처리)
        inf_count = np.isinf(X.values).sum()
        nan_count = X.isnull().values.sum()
        if inf_count > 0 or nan_count > 0:
            logger.warning(f"inf={inf_count}, NaN={nan_count} 값 발견 → 0으로 대체")
            X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        logger.info(f"피처 준비 완료: {len(available_features)}개 피처, {len(X)}개 샘플 (target={target_col})")

        return X, y, df_clean


    def train_xgboost(self, X: pd.DataFrame, y: pd.Series,
                      train_mask: np.ndarray, test_mask: np.ndarray) -> Dict:
        """XGBoost 학습 및 평가 (타겟: 수익률)

        절대가격 타겟은 트리 모델이 학습 범위 밖 가격을 예측하지 못하고(외삽 불가),
        R²도 '전일 종가 = 예측' 수준에서 0.99가 나와 의미가 없어 수익률로 학습한다.
        """
        start_time = time.time()

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        logger.info(f"[XGBoost] 데이터 분할: Train={len(X_train)}, Test={len(X_test)}")

        # 스케일링 (학습 구간으로만 fit)
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        logger.info("[XGBoost] XGBRegressor 학습 시작...")
        model = XGBRegressor(**self.xgb_hyperparameters)
        model.fit(X_train_scaled, y_train)

        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)

        tr = self.return_metrics(y_train, y_train_pred)
        te = self.return_metrics(y_test, y_test_pred)
        training_duration = time.time() - start_time

        logger.info(f"[XGBoost] 학습 완료 (소요시간: {training_duration:.2f}초)")
        logger.info(f"[XGBoost] Train R²: {tr['r2']:.4f}, 방향 적중률: {tr['direction_acc']:.2%}")
        logger.info(f"[XGBoost] Test  R²: {te['r2']:.4f}, 방향 적중률: {te['direction_acc']:.2%}")
        logger.info(f"[XGBoost] MAE(수익률): {te['mae']:.4f}, RMSE: {te['rmse']:.4f}, MAPE(가격): {te['mape']:.2f}%")

        return {
            'model': model,
            'scaler': scaler,
            'train_score': tr['r2'],
            'test_score': te['r2'],
            'mae': te['mae'],
            'rmse': te['rmse'],
            'mape': te['mape'],
            'direction_acc': te['direction_acc'],
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'total_samples': len(X),
            'training_duration': training_duration,
            'feature_columns': list(X.columns),
            'test_index': np.where(test_mask)[0],
            'y_test_pred': np.asarray(y_test_pred, dtype=float),
        }

    def make_windows(self, X_scaled: np.ndarray, df_h: pd.DataFrame, rows_mask: np.ndarray,
                     window_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """rows_mask가 True인 행마다 같은 종목의 [t-window+1, t] 피처 윈도우 생성

        서빙(_predict_with_lstm)이 '오늘 포함 최근 window일'로 예측하므로 학습도 t행을 포함한다.
        Returns: (windows[n, window, features], row_index[n])
        """
        windows, rows = [], []
        for _, group in df_h.groupby('stock_code', sort=False):
            pos = group.index.to_numpy()
            for j in range(window_size - 1, len(pos)):
                r = pos[j]
                if rows_mask[r]:
                    windows.append(X_scaled[pos[j - window_size + 1:j + 1]])
                    rows.append(r)
        if not windows:
            return np.empty((0, window_size, X_scaled.shape[1])), np.empty(0, dtype=int)
        return np.asarray(windows, dtype=np.float32), np.asarray(rows, dtype=int)

    def train_lstm(self, X: pd.DataFrame, y: pd.Series, df_h: pd.DataFrame,
                   train_mask: np.ndarray, test_mask: np.ndarray) -> Optional[Dict]:
        """LSTM 학습 및 평가 (타겟: 수익률, 날짜 기준 분할)"""
        try:
            import keras
            from keras import layers, callbacks
        except ImportError:
            logger.warning("[LSTM] Keras를 import할 수 없습니다. LSTM 학습을 건너뜁니다.")
            return None

        start_time = time.time()
        window_size = self.lstm_hyperparameters['window_size']
        logger.info(f"[LSTM] LSTM 학습 시작 (window_size={window_size})...")

        # 스케일러는 학습 구간으로만 fit (테스트 정보 누수 방지)
        feature_scaler = MinMaxScaler().fit(X[train_mask])
        X_scaled = feature_scaler.transform(X)
        target_scaler = StandardScaler().fit(y[train_mask].to_numpy().reshape(-1, 1))
        y_scaled = target_scaler.transform(y.to_numpy().reshape(-1, 1)).flatten()

        X_fit, fit_idx = self.make_windows(X_scaled, df_h, train_mask, window_size)
        X_test, test_idx = self.make_windows(X_scaled, df_h, test_mask, window_size)

        if len(X_fit) < 200 or len(X_test) == 0:
            logger.warning(f"[LSTM] 데이터가 부족합니다 (train={len(X_fit)}, test={len(X_test)})")
            return None

        # 조기 종료용 검증셋: 학습 구간의 마지막 10% 거래일 (테스트셋을 학습 제어에 쓰지 않음)
        fit_dates = df_h['date'].to_numpy()[fit_idx]
        uniq = np.sort(np.unique(fit_dates))
        val_cut = uniq[int(len(uniq) * 0.9)]
        is_val = fit_dates >= val_cut
        X_train, train_idx = X_fit[~is_val], fit_idx[~is_val]
        X_val, val_idx = X_fit[is_val], fit_idx[is_val]
        y_train, y_val, y_test = y_scaled[train_idx], y_scaled[val_idx], y_scaled[test_idx]

        logger.info(f"[LSTM] 데이터 분할: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        logger.info(f"[LSTM] 입력 형태: {X_train.shape}")  # (samples, window, features)

        # LSTM 모델 구성
        model = keras.Sequential([
            layers.LSTM(
                self.lstm_hyperparameters['lstm_units_1'],
                return_sequences=True,
                input_shape=(window_size, X_train.shape[2])
            ),
            layers.Dropout(self.lstm_hyperparameters['dropout']),
            layers.LSTM(self.lstm_hyperparameters['lstm_units_2']),
            layers.Dropout(self.lstm_hyperparameters['dropout']),
            layers.Dense(self.lstm_hyperparameters['dense_units'], activation='relu'),
            layers.Dense(1)
        ])

        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        # 콜백
        cb = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.lstm_hyperparameters['patience'],
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]

        # 학습
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.lstm_hyperparameters['epochs'],
            batch_size=self.lstm_hyperparameters['batch_size'],
            callbacks=cb,
            verbose=1
        )

        # 예측 및 역변환 (수익률)
        y_train_pred_scaled = model.predict(X_train, verbose=0).flatten()
        y_test_pred_scaled = model.predict(X_test, verbose=0).flatten()
        y_train_pred = target_scaler.inverse_transform(y_train_pred_scaled.reshape(-1, 1)).flatten()
        y_test_pred = target_scaler.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()

        y_np = y.to_numpy()
        tr = self.return_metrics(y_np[train_idx], y_train_pred)
        te = self.return_metrics(y_np[test_idx], y_test_pred)
        training_duration = time.time() - start_time

        logger.info(f"[LSTM] 학습 완료 (소요시간: {training_duration:.2f}초)")
        logger.info(f"[LSTM] Train R²: {tr['r2']:.4f}, 방향 적중률: {tr['direction_acc']:.2%}")
        logger.info(f"[LSTM] Test  R²: {te['r2']:.4f}, 방향 적중률: {te['direction_acc']:.2%}")
        logger.info(f"[LSTM] MAE(수익률): {te['mae']:.4f}, RMSE: {te['rmse']:.4f}, MAPE(가격): {te['mape']:.2f}%")

        # 모델을 ONNX로 직렬화 (백엔드는 TensorFlow 없이 onnxruntime으로 추론)
        # 변환 후 테스트셋 예측값과 비교 검증 — 불일치 시 저장하지 않음
        try:
            from ml.onnx_export import keras_to_onnx_bytes, verify_onnx
            model_bytes = keras_to_onnx_bytes(model)
            n_verify = min(len(X_test), 256)
            max_diff = verify_onnx(model, model_bytes, X_test[:n_verify],
                                   keras_pred=y_test_pred_scaled[:n_verify])
            logger.info(f"[LSTM] ONNX 변환 완료 ({len(model_bytes)/1024:.1f}KB, max_diff={max_diff:.2e})")
        except Exception as e:
            logger.error(f"[LSTM] ONNX 변환 실패 — LSTM 모델을 저장하지 않습니다: {e}")
            return None

        return {
            'model_bytes': model_bytes,
            'scaler_dict': {'feature_scaler': feature_scaler, 'target_scaler': target_scaler},
            'train_score': tr['r2'],
            'test_score': te['r2'],
            'mae': te['mae'],
            'rmse': te['rmse'],
            'mape': te['mape'],
            'direction_acc': te['direction_acc'],
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'total_samples': len(X),
            'training_duration': training_duration,
            'feature_columns': list(X.columns),
            'test_index': test_idx,
            'y_test_pred': np.asarray(y_test_pred, dtype=float),
        }

    def get_current_active_model_by_type(self, model_type: str) -> Optional[ModelTrainingHistory]:
        """특정 model_type의 현재 활성화된 모델 조회"""
        with self.Session() as session:
            result = session.execute(
                select(ModelTrainingHistory)
                .where(ModelTrainingHistory.is_active == True)
                .where(ModelTrainingHistory.model_type == model_type)
                .order_by(ModelTrainingHistory.trained_at.desc())
                .limit(1)
            )
            return result.scalar_one_or_none()

    def get_next_version(self) -> str:
        """다음 버전 번호 생성"""
        with self.Session() as session:
            result = session.execute(
                select(ModelTrainingHistory)
                .order_by(ModelTrainingHistory.id.desc())
                .limit(1)
            )
            latest = result.scalar_one_or_none()

            if latest:
                # v1, v2, ... 형식에서 숫자 추출
                try:
                    version_num = int(latest.model_version.replace('v', ''))
                    return f"v{version_num + 1}"
                except:
                    pass

            return "v1"

    def save_xgboost_to_db(self, results: Dict, activate: bool = False, learned_weights: Optional[Tuple[float, float]] = None, horizon_days: int = 1, test_start: Optional[pd.Timestamp] = None) -> ModelTrainingHistory:
        """XGBoost 학습 결과를 DB에 저장"""
        model_binary = pickle.dumps(results['model'])
        scaler_binary = pickle.dumps(results['scaler'])

        version = self.get_next_version()
        model_type = f"XGBoostRegressor_{horizon_days}d"
        model_name = f"xgboost_{horizon_days}d_{version}.pkl"

        with self.Session() as session:
            # model_type별 활성화 (같은 type만 비활성화)
            if activate:
                session.execute(
                    update(ModelTrainingHistory)
                    .where(ModelTrainingHistory.is_active == True)
                    .where(ModelTrainingHistory.model_type == model_type)
                    .values(is_active=False)
                )

            history = ModelTrainingHistory(
                model_name=model_name,
                model_type=model_type,
                model_version=version,
                hyperparameters=json.dumps(self.xgb_hyperparameters),
                feature_columns=json.dumps(results['feature_columns']),
                scaler_type="MinMaxScaler",
                train_samples=results['train_samples'],
                test_samples=results['test_samples'],
                total_samples=results['total_samples'],
                train_score=float(results['train_score']),
                test_score=float(results['test_score']),
                mae=float(results['mae']) if results['mae'] is not None else None,
                rmse=float(results['rmse']) if results['rmse'] is not None else None,
                mape=float(results['mape']) if results['mape'] is not None else None,
                model_binary=model_binary,
                scaler_binary=scaler_binary,
                is_active=activate,
                trained_by="batch",
                training_duration_sec=float(results['training_duration']),
                notes=json.dumps({
                    "trained_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    "horizon_days": horizon_days,
                    # 서빙은 target == "return"이면 현재가 × (1 + 예측값)으로 환산 (없으면 레거시 절대가격)
                    "target": "return",
                    "test_direction_acc": round(results['direction_acc'], 4),
                    "test_start": str(test_start.date()) if test_start is not None else None,
                    "ensemble_xgb_weight": round(learned_weights[0], 4) if learned_weights else None,
                    "ensemble_lstm_weight": round(learned_weights[1], 4) if learned_weights else None,
                })
            )

            session.add(history)
            session.commit()
            session.refresh(history)

            logger.info(f"[XGBoost_{horizon_days}d] DB 저장 완료: ID={history.id}, Version={version}, Active={activate}")
            return history

    def save_lstm_to_db(self, results: Dict, activate: bool = False, learned_weights: Optional[Tuple[float, float]] = None, horizon_days: int = 1, test_start: Optional[pd.Timestamp] = None) -> ModelTrainingHistory:
        """LSTM 학습 결과를 DB에 저장"""
        model_binary = results['model_bytes']
        scaler_binary = pickle.dumps(results['scaler_dict'])

        version = self.get_next_version()
        model_type = f"LSTM_{horizon_days}d"
        model_name = f"lstm_{horizon_days}d_{version}.onnx"

        with self.Session() as session:
            # model_type별 활성화 (같은 type만 비활성화)
            if activate:
                session.execute(
                    update(ModelTrainingHistory)
                    .where(ModelTrainingHistory.is_active == True)
                    .where(ModelTrainingHistory.model_type == model_type)
                    .values(is_active=False)
                )

            history = ModelTrainingHistory(
                model_name=model_name,
                model_type=model_type,
                model_version=version,
                hyperparameters=json.dumps(self.lstm_hyperparameters),
                feature_columns=json.dumps(results['feature_columns']),
                scaler_type="MinMaxScaler",
                train_samples=results['train_samples'],
                test_samples=results['test_samples'],
                total_samples=results['total_samples'],
                train_score=float(results['train_score']),
                test_score=float(results['test_score']),
                mae=float(results['mae']) if results['mae'] is not None else None,
                rmse=float(results['rmse']) if results['rmse'] is not None else None,
                mape=float(results['mape']) if results['mape'] is not None else None,
                model_binary=model_binary,
                scaler_binary=scaler_binary,
                is_active=activate,
                trained_by="batch",
                training_duration_sec=float(results['training_duration']),
                notes=json.dumps({
                    "trained_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    "horizon_days": horizon_days,
                    # 서빙은 target == "return"이면 현재가 × (1 + 예측값)으로 환산 (없으면 레거시 절대가격)
                    "target": "return",
                    "test_direction_acc": round(results['direction_acc'], 4),
                    "test_start": str(test_start.date()) if test_start is not None else None,
                    "ensemble_xgb_weight": round(learned_weights[0], 4) if learned_weights else None,
                    "ensemble_lstm_weight": round(learned_weights[1], 4) if learned_weights else None,
                })
            )

            session.add(history)
            session.commit()
            session.refresh(history)

            logger.info(f"[LSTM_{horizon_days}d] DB 저장 완료: ID={history.id}, Version={version}, Active={activate}")
            return history

    def save_model_files(self, results: Dict, version: str):
        """모델 파일로도 저장 (백업용)"""
        model_path = self.model_dir / f"stock_prediction_{version}.pkl"
        scaler_path = self.model_dir / f"scaler_{version}.pkl"
        metadata_path = self.model_dir / f"metadata_{version}.json"

        # 모델 저장
        with open(model_path, 'wb') as f:
            pickle.dump(results['model'], f)

        # 스케일러 저장
        with open(scaler_path, 'wb') as f:
            pickle.dump(results['scaler'], f)

        # 메타데이터 저장
        metadata = {
            'model_name': f"stock_prediction_{version}.pkl",
            'model_type': 'XGBoostRegressor',
            'target': 'return',
            'version': version,
            'trained_at': datetime.now().isoformat(),
            'train_score': results['train_score'],
            'test_score': results['test_score'],
            'mae': results['mae'],
            'rmse': results['rmse'],
            'mape': results['mape'],
            'n_samples': results['total_samples'],
            'feature_columns': results['feature_columns'],
            'hyperparameters': self.xgb_hyperparameters
        }

        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"모델 파일 저장: {model_path}")

        # 최신 버전 복사
        import shutil
        latest_model = self.model_dir / "stock_prediction_v1.pkl"
        latest_scaler = self.model_dir / "scaler.pkl"
        latest_metadata = self.model_dir / "metadata.json"

        shutil.copy(model_path, latest_model)
        shutil.copy(scaler_path, latest_scaler)
        shutil.copy(metadata_path, latest_metadata)

        logger.info("최신 모델 파일 업데이트 완료")


    def learn_ensemble_weights(self, xgb_results: Dict, lstm_results: Dict, y_ret: np.ndarray) -> Tuple[float, float]:
        """두 모델의 테스트 예측(같은 종목·날짜 행)으로 최적 앙상블 가중치 학습"""
        try:
            from scipy.optimize import minimize_scalar

            common, xi, li = np.intersect1d(xgb_results['test_index'], lstm_results['test_index'],
                                            return_indices=True)
            if len(common) == 0:
                raise ValueError("공통 테스트 행 없음")
            xp = xgb_results['y_test_pred'][xi]
            lp = lstm_results['y_test_pred'][li]
            yt = y_ret[common]

            def mse(w):
                pred = w * xp + (1.0 - w) * lp
                return float(np.mean((pred - yt) ** 2))

            result = minimize_scalar(mse, bounds=(0.0, 1.0), method='bounded')
            xgb_w = float(np.clip(result.x, 0.0, 1.0))
            lstm_w = 1.0 - xgb_w

            logger.info(f"[앙상블 가중치 학습] XGB={xgb_w:.3f}, LSTM={lstm_w:.3f} "
                        f"(공통 {len(common)}행, MSE at optimal: {result.fun:.6f})")
            return xgb_w, lstm_w

        except Exception as e:
            logger.warning(f"[앙상블 가중치 학습 실패] {e} — 기본값 사용 (XGB=0.6, LSTM=0.4)")
            return 0.6, 0.4


    def evaluate_current_model(self, record: ModelTrainingHistory, kind: str, df_h: pd.DataFrame,
                               test_mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """현재 활성 모델을 이번 테스트 기간으로 재평가 → (행 인덱스, 예측 수익률). 불가하면 None

        레거시 절대가격 모델은 예측가 / 당일 종가 - 1 로 수익률로 환산해 같은 기준으로 비교한다.
        """
        try:
            cols = json.loads(record.feature_columns) if record.feature_columns else None
            if not cols:
                logger.warning(f"[재평가] ID={record.id}: feature_columns 없음")
                return None
            missing = [c for c in cols if c not in df_h.columns]
            if missing:
                logger.warning(f"[재평가] ID={record.id}: 현재 데이터에 없는 피처 {missing}")
                return None

            Xc = df_h[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            notes = json.loads(record.notes) if record.notes else {}
            is_return = notes.get('target') == 'return'

            if kind == 'xgb':
                model = pickle.loads(record.model_binary)
                scaler = pickle.loads(record.scaler_binary)
                idx = np.where(test_mask)[0]
                pred = model.predict(scaler.transform(Xc.iloc[idx])).astype(float)
            else:
                if record.model_binary[:2] == b"PK":
                    logger.warning(f"[재평가] ID={record.id}: 레거시 .keras LSTM은 재평가하지 않음")
                    return None
                import onnxruntime as ort
                sd = pickle.loads(record.scaler_binary)
                feature_scaler, target_scaler = sd['feature_scaler'], sd['target_scaler']
                windows, idx = self.make_windows(feature_scaler.transform(Xc), df_h, test_mask,
                                                 LSTM_WINDOW_SIZE)
                if len(idx) == 0:
                    return None
                sess = ort.InferenceSession(record.model_binary, providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0].name
                out = np.concatenate([
                    sess.run(None, {inp: windows[i:i + 1024].astype(np.float32)})[0].reshape(-1)
                    for i in range(0, len(windows), 1024)
                ])
                pred = target_scaler.inverse_transform(out.reshape(-1, 1)).flatten()
                is_return = is_return or isinstance(target_scaler, StandardScaler)

            if not is_return:
                pred = pred / df_h['close'].to_numpy()[idx] - 1.0
            return idx, pred

        except Exception as e:
            logger.warning(f"[재평가] ID={record.id} 실패: {e}")
            return None

    def should_activate(self, new_results: Dict, current_model: Optional[ModelTrainingHistory],
                        current_eval: Optional[Tuple[np.ndarray, np.ndarray]],
                        y_ret: np.ndarray, label: str) -> bool:
        """새 모델 활성화 여부

        - 기존 모델 없음: 방향 적중률 >= MIN_DIRECTION_ACC
        - 기존 모델 재평가 불가(피처 불일치 등 — 서빙에서도 깨질 가능성 큼): 새 모델 활성화
        - 그 외: 같은 테스트 행에서 방향 적중률이 같거나 높고, MAE가 MAX_MAE_RATIO배 이내면 활성화
          (서로 다른 데이터로 잰 R²끼리 비교하던 방식은 모델이 몇 달씩 교체되지 않는 문제가 있었음)
        """
        new_acc = new_results['direction_acc']

        if current_model is None:
            ok = new_acc >= MIN_DIRECTION_ACC
            logger.info(f"[{label}] 기존 활성 모델 없음 — 방향 적중률 {new_acc:.2%} "
                        f"{'>=' if ok else '<'} {MIN_DIRECTION_ACC:.0%} → {'활성화' if ok else '비활성'}")
            return ok

        if current_eval is None:
            logger.warning(f"[{label}] 기존 모델(ID={current_model.id}) 재평가 불가 — 새 모델 활성화")
            return True

        cur_idx, cur_pred = current_eval
        common, ni, ci = np.intersect1d(new_results['test_index'], cur_idx, return_indices=True)
        if len(common) == 0:
            logger.warning(f"[{label}] 기존 모델과 공통 테스트 행 없음 — 새 모델 활성화")
            return True

        yt = y_ret[common]
        new_m = self.return_metrics(yt, new_results['y_test_pred'][ni])
        cur_m = self.return_metrics(yt, cur_pred[ci])
        logger.info(f"[{label}] 같은 테스트 {len(common)}행 비교 — "
                    f"기존(ID={current_model.id}) 방향 {cur_m['direction_acc']:.2%}, MAE {cur_m['mae']:.4f} / "
                    f"신규 방향 {new_m['direction_acc']:.2%}, MAE {new_m['mae']:.4f}")

        if new_m['direction_acc'] < cur_m['direction_acc']:
            logger.info(f"[{label}] 방향 적중률이 낮아 활성화하지 않음")
            return False
        if new_m['mae'] > cur_m['mae'] * MAX_MAE_RATIO:
            logger.info(f"[{label}] MAE가 기존 대비 {MAX_MAE_RATIO}배 초과 — 활성화하지 않음")
            return False
        return True

    def run(self, activate_anyway: bool = False):
        """전체 배치 실행 (단기 1d + 장기 20d, XGBoost + LSTM)"""
        logger.info("=" * 60)
        logger.info("일배치 모델 학습 시작 (1d + 20d, XGBoost + LSTM)")
        logger.info(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        horizons = [
            {'days': 1,  'target_col': 'target_return',     'label': '단기(1일)'},
            {'days': 20, 'target_col': 'target_return_20d', 'label': '장기(20거래일)'},
        ]

        try:
            # 1. 데이터 로드 (1회만)
            df = self.load_training_data()
            if df is None:
                return False

            overall_success = True

            for h in horizons:
                horizon_days = h['days']
                target_col = h['target_col']
                label = h['label']

                if target_col not in df.columns:
                    logger.warning(f"[{label}] 타겟 컬럼 없음 ({target_col}) — 건너뜀")
                    overall_success = False
                    continue

                logger.info("=" * 60)
                logger.info(f"[{label}] 학습 시작 (horizon={horizon_days}d, target={target_col})")
                logger.info("=" * 60)

                # 2. 피처 준비 + 날짜 기준 분할
                X, y, df_h = self.prepare_features(df, target_col=target_col)
                y_ret = y.to_numpy(dtype=float)
                train_mask, test_mask, test_start = self.time_split(df_h, horizon_days)
                logger.info(f"[{label}] 테스트 기간: {test_start.date()} ~ "
                            f"(train={int(train_mask.sum())}, test={int(test_mask.sum())}, "
                            f"embargo={horizon_days}거래일)")

                # === XGBoost / LSTM 학습 (둘 다 수익률 타겟) ===
                logger.info(f"[XGBoost_{horizon_days}d] 학습 시작")
                xgb_results = self.train_xgboost(X, y, train_mask, test_mask)

                logger.info(f"[LSTM_{horizon_days}d] 학습 시작")
                lstm_results = self.train_lstm(X, y, df_h, train_mask, test_mask)

                # === 앙상블 가중치 학습 ===
                learned_weights = None
                if lstm_results is not None:
                    logger.info(f"[앙상블_{horizon_days}d] 최적 가중치 학습")
                    learned_weights = self.learn_ensemble_weights(xgb_results, lstm_results, y_ret)

                # === XGBoost 활성화 판단 (기존 모델을 같은 테스트 기간으로 재평가) ===
                current_xgb = self.get_current_active_model_by_type(f'XGBoostRegressor_{horizon_days}d')
                cur_xgb_eval = (self.evaluate_current_model(current_xgb, 'xgb', df_h, test_mask)
                                if current_xgb else None)
                xgb_activate = activate_anyway or self.should_activate(
                    xgb_results, current_xgb, cur_xgb_eval, y_ret, f"XGBoost_{horizon_days}d")
                xgb_history = self.save_xgboost_to_db(
                    xgb_results, activate=xgb_activate, learned_weights=learned_weights,
                    horizon_days=horizon_days, test_start=test_start
                )
                if xgb_activate and horizon_days == 1:
                    self.save_model_files(xgb_results, xgb_history.model_version)

                # === LSTM 활성화 판단 ===
                lstm_history = None
                if lstm_results is not None:
                    current_lstm = self.get_current_active_model_by_type(f'LSTM_{horizon_days}d')
                    cur_lstm_eval = (self.evaluate_current_model(current_lstm, 'lstm', df_h, test_mask)
                                     if current_lstm else None)
                    lstm_activate = activate_anyway or self.should_activate(
                        lstm_results, current_lstm, cur_lstm_eval, y_ret, f"LSTM_{horizon_days}d")
                    lstm_history = self.save_lstm_to_db(
                        lstm_results, activate=lstm_activate, learned_weights=learned_weights,
                        horizon_days=horizon_days, test_start=test_start
                    )
                else:
                    logger.warning(f"[LSTM_{horizon_days}d] LSTM 학습 건너뜀")

                # 결과 요약
                logger.info(f"[{label}] XGBoost: R²={xgb_results['test_score']:.4f}, "
                            f"방향={xgb_results['direction_acc']:.2%}, Active={xgb_activate}")
                if lstm_history:
                    logger.info(f"[{label}] LSTM: R²={lstm_results['test_score']:.4f}, "
                                f"방향={lstm_results['direction_acc']:.2%}, Active={lstm_history.is_active}")
                if learned_weights:
                    logger.info(f"[{label}] 앙상블 가중치: XGB={learned_weights[0]:.3f}, LSTM={learned_weights[1]:.3f}")

            logger.info("=" * 60)
            logger.info("일배치 모델 학습 완료")
            logger.info("=" * 60)

            return overall_success

        except Exception as e:
            logger.error(f"배치 실행 실패: {e}", exc_info=True)
            return False


def main():
    parser = argparse.ArgumentParser(description="일배치 ML 모델 학습 (XGBoost + LSTM)")
    parser.add_argument(
        '--activate-anyway',
        action='store_true',
        help='성능 무관하게 새 모델 활성화'
    )

    args = parser.parse_args()

    trainer = DailyModelTrainer()
    success = trainer.run(activate_anyway=args.activate_anyway)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
