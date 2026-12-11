"""공통 인증 의존성

- get_current_user_id / require_user_id : JWT(헤더 또는 HttpOnly 쿠키) + Redis 세션으로 사용자 ID 확인
- get_user_kis_client                   : 로그인 사용자 본인의 KIS 키로 만든 클라이언트 (주문/잔고용)
- require_admin                         : X-Admin-Token 헤더로 운영용 API 보호
"""
import logging
import secrets
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.user import User
from app.services.auth import decrypt_data, get_session_manager, verify_token
from app.services.kis_api import KISAPIClient

logger = logging.getLogger(__name__)
security = HTTPBearer(auto_error=False)


def _extract_token(request: Request, credentials: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    if credentials:
        return credentials.credentials
    return request.cookies.get("access_token")


def get_session(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[dict]:
    """유효한 세션 정보 (없으면 None)"""
    token = _extract_token(request, credentials)
    if not token:
        return None

    payload = verify_token(token)
    if not payload:
        return None

    session_id = payload.get("session_id")
    if not session_id:
        return None

    return get_session_manager().get_session(session_id)


def get_current_user_id(session: Optional[dict] = Depends(get_session)) -> Optional[int]:
    """현재 사용자 ID (비로그인이면 None)"""
    return session.get("user_id") if session else None


def require_user_id(user_id: Optional[int] = Depends(get_current_user_id)) -> int:
    """로그인 필수 - 사용자 ID 반환, 아니면 401"""
    if not user_id:
        raise HTTPException(status_code=401, detail="인증이 필요합니다")
    return user_id


async def get_user_kis_client(
    user_id: int = Depends(require_user_id),
    db: AsyncSession = Depends(get_db),
) -> KISAPIClient:
    """로그인 사용자 본인 계좌의 KIS 클라이언트

    주문·잔고·주문내역은 반드시 이것을 사용한다 (서버 공용 계좌 사용 금지).
    """
    user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="인증이 필요합니다")

    if not (user.kis_api_key and user.kis_api_secret and user.kis_account_no):
        raise HTTPException(status_code=400, detail="KIS API 정보가 등록되지 않은 계정입니다")

    try:
        app_key = decrypt_data(user.kis_api_key)
        app_secret = decrypt_data(user.kis_api_secret)
    except Exception:
        logger.error(f"KIS 키 복호화 실패: user={user_id}")
        raise HTTPException(status_code=400, detail="KIS API 정보를 확인할 수 없습니다. 다시 로그인해주세요")

    settings = get_settings()
    return KISAPIClient(
        app_key=app_key,
        app_secret=app_secret,
        account_number=user.kis_account_no,
        account_product_code=user.kis_account_product_code or "01",
        base_url=settings.kis_base_url,
        use_mock=settings.kis_use_mock,
        cust_type=settings.kis_cust_type,
    )


def require_admin(x_admin_token: Optional[str] = Header(None)) -> None:
    """운영용 API 보호: ADMIN_API_TOKEN 미설정 시 항상 거부"""
    expected = get_settings().admin_api_token
    if not expected:
        raise HTTPException(status_code=403, detail="관리자 API가 비활성화되어 있습니다")
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="권한이 없습니다")
