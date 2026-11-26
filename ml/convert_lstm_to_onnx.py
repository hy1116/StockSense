"""DB에 저장된 레거시 .keras LSTM 모델을 ONNX로 일괄 변환

백엔드는 onnxruntime으로만 LSTM을 추론하므로(TensorFlow 미설치), 이전에 .keras
형식으로 저장된 모델은 이 스크립트로 1회 변환해야 앙상블에 사용된다.
keras/tensorflow가 있는 ML 환경(ml/Dockerfile 이미지)에서 실행한다.

각 모델은 무작위 입력으로 Keras↔ONNX 출력 일치를 검증한 뒤에만 DB를 갱신한다.
(model_binary를 덮어쓰므로 원본 .keras 바이너리는 남지 않는다)

Usage:
    python ml/convert_lstm_to_onnx.py              # 활성 LSTM 모델만 변환
    python ml/convert_lstm_to_onnx.py --all        # 모든 .keras LSTM 모델 변환
    python ml/convert_lstm_to_onnx.py --dry-run    # 변환/검증만 하고 DB는 변경하지 않음
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.models.ml_model import ModelTrainingHistory
from ml.logger import get_logger
from ml.onnx_export import keras_to_onnx_bytes, verify_onnx

logger = get_logger("convert_lstm_to_onnx")

LSTM_TYPES = ['LSTM', 'LSTM_1d', 'LSTM_20d']


def _load_keras(model_bytes: bytes):
    import keras

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.keras', delete=False) as tmp:
            tmp.write(model_bytes)
            tmp_path = tmp.name
        return keras.models.load_model(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    parser = argparse.ArgumentParser(description="레거시 .keras LSTM 모델 → ONNX 변환")
    parser.add_argument('--all', action='store_true', help='비활성 모델까지 모두 변환')
    parser.add_argument('--dry-run', action='store_true', help='DB를 변경하지 않음')
    args = parser.parse_args()

    db_url = get_settings().database_url.replace("+asyncpg", "").replace("+aiosqlite", "")
    Session = sessionmaker(bind=create_engine(db_url))

    converted = skipped = failed = 0
    with Session() as session:
        query = select(ModelTrainingHistory).where(ModelTrainingHistory.model_type.in_(LSTM_TYPES))
        if not args.all:
            query = query.where(ModelTrainingHistory.is_active == True)
        records = session.execute(query.order_by(ModelTrainingHistory.id)).scalars().all()

        for rec in records:
            label = f"ID={rec.id} {rec.model_type} {rec.model_version}"
            if not rec.model_binary or rec.model_binary[:2] != b"PK":
                logger.info(f"[건너뜀] {label}: 이미 ONNX이거나 바이너리 없음")
                skipped += 1
                continue
            try:
                model = _load_keras(rec.model_binary)
                onnx_bytes = keras_to_onnx_bytes(model)
                _, window, n_features = model.input_shape
                sample = np.random.default_rng(0).random((64, window, n_features), dtype=np.float32)
                max_diff = verify_onnx(model, onnx_bytes, sample)

                logger.info(f"[변환] {label}: {len(rec.model_binary)/1024:.1f}KB → "
                            f"{len(onnx_bytes)/1024:.1f}KB (max_diff={max_diff:.2e})")
                if not args.dry_run:
                    rec.model_binary = onnx_bytes
                    if rec.model_name.endswith('.keras'):
                        rec.model_name = rec.model_name[:-len('.keras')] + '.onnx'
                    session.commit()
                converted += 1
            except Exception as e:
                session.rollback()
                logger.error(f"[실패] {label}: {e}")
                failed += 1

    logger.info(f"완료: 변환 {converted}, 건너뜀 {skipped}, 실패 {failed}"
                + (" (dry-run: DB 변경 없음)" if args.dry_run else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
