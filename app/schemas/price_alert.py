"""주가 알림 Pydantic 스키마"""
from pydantic import BaseModel, Field, model_validator
from datetime import datetime
from typing import Optional, Literal

AlertCondition = Literal["above", "below", "rate_above", "rate_below"]
RATE_CONDITIONS = ("rate_above", "rate_below")
MAX_RATE = 30.0  # 국내 주식 일일 가격제한폭


def validate_target(condition: Optional[str], target_price: Optional[float]) -> None:
    """등락률 조건이면 목표값은 0 초과 30 이하(%)"""
    if condition in RATE_CONDITIONS and target_price is not None and target_price > MAX_RATE:
        raise ValueError(f"등락률 알림은 {MAX_RATE:g}% 이하로 설정해주세요")


class PriceAlertCreate(BaseModel):
    """알림 생성 요청"""
    stock_code: str = Field(..., min_length=6, max_length=6, examples=["005930"])
    stock_name: Optional[str] = Field(None, examples=["삼성전자"])
    condition: AlertCondition = Field(
        ...,
        description=(
            "above: 현재가 ≥ 목표가 / below: 현재가 ≤ 목표가 / "
            "rate_above: 당일 등락률 ≥ +N% / rate_below: 당일 등락률 ≤ -N%"
        ),
    )
    target_price: float = Field(
        ..., gt=0, description="목표값: 가격 조건이면 원, 등락률 조건이면 % (양수, 예: 5 → ±5%)"
    )

    @model_validator(mode="after")
    def _check_target(self):
        validate_target(self.condition, self.target_price)
        return self


class PriceAlertUpdate(BaseModel):
    """알림 수정 요청"""
    is_active: Optional[bool] = None
    target_price: Optional[float] = Field(None, gt=0)
    condition: Optional[AlertCondition] = None


class PriceAlertResponse(BaseModel):
    """알림 응답"""
    id: int
    user_id: int
    stock_code: str
    stock_name: Optional[str]
    condition: str
    target_price: float
    is_active: bool
    is_triggered: bool
    triggered_price: Optional[float]
    triggered_at: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True
