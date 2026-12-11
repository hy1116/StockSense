"""보안 회귀 테스트

- 계좌 관련 API(주문/잔고/주문내역)와 비용이 드는 API는 로그인 필수
- 운영용 API는 관리자 토큰 필수
- 예전 키(기본 JWT 키)로 암호화된 KIS 키도 복호화되고 새 키로 재암호화됨

실행: pytest tests/test_security.py
DB·Redis·Kafka 없이 돈다 (lifespan을 실행하지 않고, 인증 단계에서 요청이 끝남).
"""
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app.config import DEFAULT_JWT_SECRET, Settings, get_settings
from app.main import app
from app.services import auth as auth_service

client = TestClient(app)


@pytest.mark.parametrize("method,path,body", [
    ("get", "/api/portfolio/balance", None),
    ("get", "/api/portfolio/orders", None),
    ("post", "/api/portfolio/buy", {"stock_code": "005930", "quantity": 1, "price": 1000, "order_type": "00"}),
    ("post", "/api/portfolio/sell", {"stock_code": "005930", "quantity": 1, "price": 1000, "order_type": "00"}),
    ("post", "/api/portfolio/portfolio/ai-opinion", {"holdings": [{"stock_name": "삼성전자"}]}),
    ("get", "/api/alerts/stream", None),
    ("get", "/api/alerts", None),
])
def test_login_required(method, path, body):
    response = getattr(client, method)(path, json=body) if body else getattr(client, method)(path)
    assert response.status_code == 401, response.text


ADMIN_ENDPOINTS = [
    ("/api/ml-models/activate", {"model_id": 1}),
    ("/api/news/crawl", {"stock_code": "005930"}),
    ("/api/news/search-crawl", {"stock_code": "005930"}),
    ("/api/news/summarize-batch", None),
]


@pytest.fixture
def admin_token(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "admin_api_token", "test-admin-token")
    return "test-admin-token"


@pytest.mark.parametrize("path,body", ADMIN_ENDPOINTS)
def test_admin_disabled_when_token_unset(monkeypatch, path, body):
    monkeypatch.setattr(get_settings(), "admin_api_token", "")
    response = client.post(path, json=body, headers={"X-Admin-Token": ""})
    assert response.status_code == 403


@pytest.mark.parametrize("path,body", ADMIN_ENDPOINTS)
def test_admin_rejects_wrong_token(admin_token, path, body):
    assert client.post(path, json=body).status_code == 403
    assert client.post(path, json=body, headers={"X-Admin-Token": "wrong"}).status_code == 403


def test_jwt_secret_alias(monkeypatch):
    """k8s는 JWT_SECRET 이름으로 주입한다"""
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.setenv("JWT_SECRET", "from-k8s-secret")
    assert Settings(_env_file=None).jwt_secret_key == "from-k8s-secret"


@pytest.fixture
def keys(monkeypatch):
    """ENCRYPTION_KEY와 실제 JWT 키가 설정된 상태"""
    monkeypatch.setattr(auth_service.settings, "encryption_key", "new-encryption-key")
    monkeypatch.setattr(auth_service.settings, "jwt_secret_key", "real-jwt-secret")
    auth_service._get_fernet_keys.cache_clear()
    yield
    auth_service._get_fernet_keys.cache_clear()


def test_legacy_encrypted_kis_key_is_readable_and_reencrypted(keys):
    # 예전 방식: 기본 JWT 키에서 파생한 키로 암호화된 값
    legacy = Fernet(auth_service._derive_fernet_key(DEFAULT_JWT_SECRET)).encrypt(b"kis-app-key").decode()

    assert auth_service.decrypt_data(legacy) == "kis-app-key"
    assert auth_service.needs_reencrypt(legacy)

    rotated = auth_service.reencrypt(legacy)
    assert not auth_service.needs_reencrypt(rotated)
    assert auth_service.decrypt_data(rotated) == "kis-app-key"
    # 새 값은 ENCRYPTION_KEY로만 풀린다
    assert Fernet(auth_service._derive_fernet_key("new-encryption-key")).decrypt(rotated.encode()) == b"kis-app-key"


def test_new_data_uses_encryption_key(keys):
    token = auth_service.encrypt_data("secret")
    assert not auth_service.needs_reencrypt(token)
    assert Fernet(auth_service._derive_fernet_key("new-encryption-key")).decrypt(token.encode()) == b"secret"
