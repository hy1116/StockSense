from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings
from functools import lru_cache

DEFAULT_JWT_SECRET = "your-super-secret-key-change-in-production"


class Settings(BaseSettings):
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    database_url: str = "postgresql+asyncpg://postgres:password@localhost:5432/stocksense"

    model_path: str = "./models"
    data_path: str = "./data"

    log_level: str = "INFO"

    # Google Gemini API
    gemini_api_key: str = ""

    # Stock API Keys (optional)
    alpha_vantage_api_key: str = ""
    finnhub_api_key: str = ""

    # Korea Investment & Securities API
    kis_app_key: str = ""
    kis_app_secret: str = ""
    kis_account_number: str = ""
    kis_account_product_code: str = "01"
    kis_base_url: str = "https://openapi.koreainvestment.com:9443"
    kis_use_mock: bool = False
    kis_cust_type: str = "P"

    # Redis Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str = ""

    # JWT Configuration
    # k8s 매니페스트는 JWT_SECRET 이름으로 주입하므로 두 이름 모두 허용
    jwt_secret_key: str = Field(
        DEFAULT_JWT_SECRET,
        validation_alias=AliasChoices("jwt_secret_key", "jwt_secret"),
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24  # 24시간

    # 사용자 KIS 키 암호화 키 (JWT 키와 분리). 비어 있으면 JWT 키에서 파생 (하위 호환)
    encryption_key: str = ""

    # 운영용 API(모델 활성화, 뉴스 크롤링 등) 보호 토큰. 비어 있으면 해당 API 전부 거부
    admin_api_token: str = ""

    # Session Configuration
    session_expire_seconds: int = 60 * 60 * 24  # 24시간

    # Kafka Configuration
    # 로컬 개발: localhost:9092 / Docker 컨테이너: kafka:29092
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_stock_price_topic: str = "stock-price"
    kafka_alert_triggered_topic: str = "price-alert-triggered"
    kafka_poll_interval_seconds: int = 10  # 주가 폴링 주기 (초)

    # CORS Configuration
    cors_origins: str = "https://stocksense.hypepia.com,http://localhost:3000"

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings():
    return Settings()
