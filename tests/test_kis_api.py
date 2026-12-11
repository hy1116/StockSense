"""KIS 실전/모의 거래 코드 선택

예전 버그: use_mock 플래그로 tr_id만 바꿔서, 실전 서버에서 매수는 실전 코드(TTTC0802U)로,
매도·주문내역은 모의 코드(VTTC…)로 나가 실패했다. 이제 접속 서버로 결정한다.
"""
import pytest

from app.services.kis_api import KISAPIClient, MOCK_BASE_URL, REAL_BASE_URL

TRADING_TR_IDS = ["TTTC8434R", "TTTC0802U", "TTTC0801U", "TTTC8001R"]  # 잔고, 매수, 매도, 주문내역


def _client(base_url, use_mock):
    return KISAPIClient(app_key="k", app_secret="s", account_number="12345678", base_url=base_url, use_mock=use_mock)


@pytest.mark.parametrize("use_mock", [True, False])
def test_real_server_always_uses_real_codes(use_mock):
    client = _client(REAL_BASE_URL, use_mock)
    assert not client.use_mock
    assert [client._trading_tr_id(t) for t in TRADING_TR_IDS] == TRADING_TR_IDS


@pytest.mark.parametrize("use_mock", [True, False])
def test_mock_server_uses_mock_codes(use_mock):
    client = _client(MOCK_BASE_URL, use_mock)
    assert client.use_mock
    assert [client._trading_tr_id(t) for t in TRADING_TR_IDS] == [
        "VTTC8434R", "VTTC0802U", "VTTC0801U", "VTTC8001R",
    ]
