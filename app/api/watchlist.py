"""관심종목 API 라우터"""
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete, text

from app.api.deps import get_current_user_id, require_user_id as require_auth_user_id
from app.database import get_db
from app.models.watchlist import Watchlist
from app.models.stock import Stock, Prediction
from app.schemas.watchlist import (
    WatchlistAddRequest, WatchlistItemResponse,
    WatchlistListResponse, WatchlistCheckResponse
)
from app.services.naver_finance import get_naver_finance_client

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/watchlist", tags=["watchlist"])


async def _get_latest_predictions(db: AsyncSession, stock_codes: list[str]) -> dict:
    """종목코드별 가장 최근 예측 1건 (PostgreSQL DISTINCT ON)"""
    if not stock_codes:
        return {}
    try:
        result = await db.execute(
            select(Prediction)
            .where(Prediction.stock_code.in_(stock_codes))
            .order_by(
                Prediction.stock_code,
                Prediction.prediction_date.desc(),
                Prediction.created_at.desc(),
            )
            .distinct(Prediction.stock_code)
        )
        return {p.stock_code: p for p in result.scalars().all()}
    except Exception as e:
        logger.warning(f"Failed to load latest predictions: {e}")
        return {}


# ===== API 엔드포인트 =====

@router.get("/", response_model=WatchlistListResponse)
async def get_watchlist(
    db: AsyncSession = Depends(get_db),
    current_user_id: int = Depends(require_auth_user_id),
):
    """관심종목 목록 조회 (현재가 포함)

    현재가는 네이버 금융(비동기)으로 전 종목 동시 조회.
    예전엔 동기 KIS 호출을 종목 수만큼 순차 실행해 그동안 서버 이벤트 루프 전체가 멈췄다.
    """
    try:
        # 관심종목 + stocks 테이블 조인으로 종목명/시장 가져오기
        query = (
            select(Watchlist, Stock.stock_name, Stock.market)
            .outerjoin(Stock, Watchlist.stock_code == Stock.stock_code)
            .where(Watchlist.user_id == current_user_id)
            .order_by(Watchlist.created_at.desc())
        )
        result = await db.execute(query)
        rows = result.all()

        # 종목별 가장 최근 AI 예측 (모델 재실행 없이 저장된 결과만 사용)
        latest_predictions = await _get_latest_predictions(
            db, [w.stock_code for w, _, _ in rows]
        )

        # 현재가 동시 조회 (실패한 종목은 결과에서 빠짐 → '-' 표시)
        prices: dict = {}
        if rows:
            try:
                prices = await get_naver_finance_client().get_prices_bulk(
                    [w.stock_code for w, _, _ in rows]
                )
            except Exception as e:
                logger.warning(f"Failed to fetch watchlist prices: {e}")

        items = []
        for watchlist_item, stock_name, market in rows:
            price = prices.get(watchlist_item.stock_code) or {}
            current_price = price.get("price") or None
            change_rate = price.get("change_rate") if price else None
            change_price = price.get("change") if price else None
            # stocks 테이블에 종목명이 없으면 시세 응답에서 가져오기
            if not stock_name:
                stock_name = price.get("stock_name")

            pred = latest_predictions.get(watchlist_item.stock_code)
            predicted_change_rate = None
            if pred and pred.current_price:
                predicted_change_rate = round(
                    (pred.predicted_price - pred.current_price) / pred.current_price * 100, 2
                )

            items.append(WatchlistItemResponse(
                id=watchlist_item.id,
                stock_code=watchlist_item.stock_code,
                stock_name=stock_name or watchlist_item.stock_code,
                market=market,
                current_price=current_price,
                change_rate=change_rate,
                change_price=change_price,
                predicted_price=pred.predicted_price if pred else None,
                predicted_change_rate=predicted_change_rate,
                prediction_trend=pred.trend if pred else None,
                prediction_date=pred.prediction_date if pred else None,
                created_at=watchlist_item.created_at
            ))

        return WatchlistListResponse(items=items, total=len(items))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching watchlist: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="관심종목 조회 중 오류가 발생했습니다")


@router.post("/{stock_code}")
async def add_to_watchlist(
    stock_code: str,
    request_data: WatchlistAddRequest,
    db: AsyncSession = Depends(get_db),
    current_user_id: int = Depends(require_auth_user_id)
):
    """관심종목 등록 + stocks 테이블에 수집대상 자동 추가"""
    try:
        # 1. 이미 등록되어 있는지 확인
        existing = await db.execute(
            select(Watchlist).where(
                Watchlist.user_id == current_user_id,
                Watchlist.stock_code == stock_code
            )
        )
        if existing.scalar_one_or_none():
            return {"success": True, "message": "이미 관심종목에 등록되어 있습니다"}

        # 2. 관심종목 추가
        new_item = Watchlist(
            user_id=current_user_id,
            stock_code=stock_code
        )
        db.add(new_item)

        # 3. stocks 테이블에 수집대상으로 자동 추가 (ON CONFLICT 시 is_active=true로 업데이트)
        await db.execute(
            text("""
                INSERT INTO stocks (stock_code, stock_name, market, is_active, priority, description)
                VALUES (:code, :name, :market, true, 0, '관심종목 등록')
                ON CONFLICT (stock_code)
                DO UPDATE SET is_active = true, updated_at = NOW()
            """),
            {
                "code": stock_code,
                "name": request_data.stock_name,
                "market": request_data.market,
            }
        )

        await db.commit()
        logger.info(f"Watchlist added: user={current_user_id}, stock={stock_code}, also added to collection targets")

        return {"success": True, "message": "관심종목에 등록되었습니다"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding to watchlist: {e}", exc_info=True)
        await db.rollback()
        raise HTTPException(status_code=500, detail="관심종목 등록 중 오류가 발생했습니다")


@router.delete("/{stock_code}")
async def remove_from_watchlist(
    stock_code: str,
    db: AsyncSession = Depends(get_db),
    current_user_id: int = Depends(require_auth_user_id)
):
    """관심종목 해제 (stocks 테이블은 건드리지 않음)"""
    try:
        result = await db.execute(
            delete(Watchlist).where(
                Watchlist.user_id == current_user_id,
                Watchlist.stock_code == stock_code
            )
        )

        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="관심종목에 등록되지 않은 종목입니다")

        await db.commit()
        logger.info(f"Watchlist removed: user={current_user_id}, stock={stock_code}")

        return {"success": True, "message": "관심종목에서 제거되었습니다"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error removing from watchlist: {e}", exc_info=True)
        await db.rollback()
        raise HTTPException(status_code=500, detail="관심종목 해제 중 오류가 발생했습니다")


@router.get("/check/{stock_code}", response_model=WatchlistCheckResponse)
async def check_watchlist(
    stock_code: str,
    db: AsyncSession = Depends(get_db),
    current_user_id: int = Depends(require_auth_user_id)
):
    """관심종목 등록 여부 확인"""
    try:
        result = await db.execute(
            select(Watchlist).where(
                Watchlist.user_id == current_user_id,
                Watchlist.stock_code == stock_code
            )
        )
        exists = result.scalar_one_or_none() is not None

        return WatchlistCheckResponse(
            is_watchlisted=exists,
            stock_code=stock_code
        )

    except Exception as e:
        logger.error(f"Error checking watchlist: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="관심종목 확인 중 오류가 발생했습니다")
