"""
한국투자증권 Open API 클라이언트
KIS (Korea Investment & Securities) API wrapper
"""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import json
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from functools import lru_cache

from app.services.redis_client import get_redis_client

logger = logging.getLogger(__name__)

REAL_BASE_URL = "https://openapi.koreainvestment.com:9443"
MOCK_SERVER_HOST = "openapivts.koreainvestment.com"
MOCK_BASE_URL = f"https://{MOCK_SERVER_HOST}:29443"


class KISAPIClient:
    """한국투자증권 OpenAPI 클라이언트"""

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        account_number: str,
        account_product_code: str = "01",
        base_url: str = "https://openapi.koreainvestment.com:9443",
        use_mock: bool = True,
        cust_type: str = "P",
    ):
        self.app_key = app_key
        self.app_secret = app_secret
        self.account_number = account_number
        self.account_product_code = account_product_code
        self.base_url = base_url
        # 모의/실전 거래 코드(tr_id)는 실제로 접속하는 서버로 결정한다.
        # (예전에는 use_mock으로 tr_id만 바꿔서, 실전 서버에 모의 코드가 섞여 매도·주문내역이 실패하고
        #  매수는 use_mock=True인데도 실전 코드로 나갔다)
        self.is_mock_server = MOCK_SERVER_HOST in base_url
        if use_mock and not self.is_mock_server:
            logger.warning(
                "KIS use_mock=True지만 base_url이 실전 서버입니다 → 실전 거래 코드를 사용합니다. "
                f"모의투자는 KIS_BASE_URL을 {MOCK_BASE_URL} 로 설정하세요"
            )
        self.use_mock = self.is_mock_server
        self.cust_type = cust_type

        # Redis 클라이언트
        self.redis = get_redis_client()
        self.token_key = f"kis_token:{self.app_key}"

        # 메모리 캐시 (fallback)
        self._access_token = None
        self._token_expiry = None

        # HTTP 세션 (timeout + retry)
        self.session = requests.Session()
        retry_strategy = Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self._default_timeout = 8

    def _log_request(self, method: str, url: str, headers: Dict, params: Dict = None, data: Dict = None):
        """KIS API 요청 로깅"""
        logger.info(f"→ KIS API {method} {url}")
        logger.info(f"  Headers: {headers}")
        if params:
            logger.info(f"  Params: {params}")
        if data:
            logger.info(f"  Body: {data}")

    def _log_response(self, method: str, url: str, status_code: int, response_data: Dict):
        """KIS API 응답 로깅"""
        logger.info(f"← KIS API {method} {url} | Status: {status_code}")
        logger.info(f"  Response: {response_data}")

    def _get_headers(self, tr_id: str, token_required: bool = True) -> Dict[str, str]:
        """API 요청 헤더 생성"""
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": self.cust_type
        }

        if token_required:
            token = self.get_access_token()
            headers["authorization"] = f"Bearer {token}"

        return headers

    def get_access_token(self) -> str:
        """접근 토큰 발급 (Redis 캐시 사용)"""
        logger.info(self.redis.is_available())
        # 1. Redis에서 토큰 조회
        if self.redis.is_available():
            cached_token = self.redis.get(self.token_key)
            if cached_token:
                logger.info("Using cached token from Redis")
                self._access_token = cached_token
                return cached_token

        # 2. 메모리 캐시 확인 (Redis 미사용 시)
        if self._access_token and self._token_expiry:
            if datetime.now() < self._token_expiry:
                logger.info("Using cached token from memory")
                return self._access_token

        # 3. 새로운 토큰 발급
        url = f"{self.base_url}/oauth2/tokenP"
        headers = {"Content-Type": "application/json"}
        data = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret
        }

        try:
            self._log_request("POST", url, headers, data=data)
            response = self.session.post(url, headers=headers, json=data, timeout=10)

            result = response.json() if response.status_code == 200 else {"error": response.text}
            self._log_response("POST", url, response.status_code, result)

            if response.status_code == 200:
                if "access_token" in result:
                    access_token = result["access_token"]
                    expires_in = int(result.get("expires_in", 86400))

                    # Redis에 토큰 저장 (만료 시간 5분 전까지)
                    if self.redis.is_available():
                        cache_expire = expires_in - 300  # 5분 여유
                        self.redis.set(self.token_key, access_token, expire=cache_expire)
                        logger.info(f"Token cached in Redis (expires in {cache_expire}s)")

                    # 메모리에도 저장 (fallback)
                    self._access_token = access_token
                    self._token_expiry = datetime.now() + timedelta(seconds=expires_in - 300)

                    return access_token
                else:
                    raise Exception(f"토큰 발급 실패 - access_token 없음: {result}")
            else:
                raise Exception(f"토큰 발급 실패 (HTTP {response.status_code}): {response.text}")

        except requests.exceptions.RequestException as e:
            raise Exception(f"토큰 발급 네트워크 오류: {str(e)}")

    def _trading_tr_id(self, real_tr_id: str) -> str:
        """계좌 거래용 tr_id: 실전 TTTC… / 모의 VTTC…"""
        return "V" + real_tr_id[1:] if self.is_mock_server else real_tr_id

    def get_balance(self) -> Dict:
        """계좌 잔고 조회"""
        tr_id = self._trading_tr_id("TTTC8434R")
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-balance"

        headers = self._get_headers(tr_id, True)
        params = {
            "CANO": self.account_number,
            "ACNT_PRDT_CD": self.account_product_code,
            "AFHR_FLPR_YN": "N",
            "OFL_YN": "",
            "INQR_DVSN": "02",
            "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "01",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": ""
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"잔고 조회 실패: {response.text}")

    def get_stock_price(self, stock_code: str) -> Dict:
        """주식 현재가 조회"""
        tr_id = "FHKST01010100"
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"

        headers = self._get_headers(tr_id)
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": stock_code
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"현재가 조회 실패: {response.text}")

    def buy_stock(
        self,
        stock_code: str,
        quantity: int,
        price: int,
        order_type: str = "00"
    ) -> Dict:
        """주식 매수

        Args:
            stock_code: 종목코드 (6자리)
            quantity: 주문수량
            price: 주문가격 (지정가) - 시장가는 0
            order_type: 주문유형 (00: 지정가, 01: 시장가)
        """
        tr_id = self._trading_tr_id("TTTC0802U")
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash"

        headers = self._get_headers(tr_id)
        data = {
            "CANO": self.account_number,
            "ACNT_PRDT_CD": self.account_product_code,
            "PDNO": stock_code,
            "ORD_DVSN": order_type,
            "ORD_QTY": str(quantity),
            "ORD_UNPR": str(price)
        }

        self._log_request("POST", url, headers, data=data)
        response = self.session.post(url, headers=headers, json=data, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("POST", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"매수 주문 실패: {response.text}")

    def sell_stock(
        self,
        stock_code: str,
        quantity: int,
        price: int,
        order_type: str = "00"
    ) -> Dict:
        """주식 매도

        Args:
            stock_code: 종목코드 (6자리)
            quantity: 주문수량
            price: 주문가격 (지정가) - 시장가는 0
            order_type: 주문유형 (00: 지정가, 01: 시장가)
        """
        tr_id = self._trading_tr_id("TTTC0801U")
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash"

        headers = self._get_headers(tr_id)
        data = {
            "CANO": self.account_number,
            "ACNT_PRDT_CD": self.account_product_code,
            "PDNO": stock_code,
            "ORD_DVSN": order_type,
            "ORD_QTY": str(quantity),
            "ORD_UNPR": str(price)
        }

        self._log_request("POST", url, headers, data=data)
        response = self.session.post(url, headers=headers, json=data, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("POST", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"매도 주문 실패: {response.text}")

    def get_daily_chart(self, stock_code: str, period: str = "D", count: int = 100) -> Dict:
        """주식 차트 데이터 조회

        Args:
            stock_code: 종목코드 (6자리)
            period: 기간 구분 (D: 일, W: 주, M: 월)
            count: 조회 개수 (최대 100)
        """
        from datetime import datetime, timedelta

        tr_id = "FHKST03010100"
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"

        end_date = datetime.now().strftime("%Y%m%d")
        # period에 따라 조회 기간 조정
        if period == "D":
            start_date = (datetime.now() - timedelta(days=200)).strftime("%Y%m%d")
        elif period == "W":
            start_date = (datetime.now() - timedelta(days=730)).strftime("%Y%m%d")
        else:  # M
            start_date = (datetime.now() - timedelta(days=1825)).strftime("%Y%m%d")

        headers = self._get_headers(tr_id)
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": stock_code,
            "FID_INPUT_DATE_1": start_date,
            "FID_INPUT_DATE_2": end_date,
            "FID_PERIOD_DIV_CODE": period,
            "FID_ORG_ADJ_PRC": "0"
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"차트 데이터 조회 실패: {response.text}")

    def get_minute_chart(self, stock_code: str, interval: int = 1) -> Dict:
        """주식 당일 분봉 조회 (페이징으로 전체 장중 데이터 수집)

        Args:
            stock_code: 종목코드 (6자리)
            interval: 분봉 간격 (분 단위, 1/5/10/30/60)

        Returns:
            당일 분봉 데이터 (09:00 ~ 현재시간)
        """
        import time as _time

        tr_id = "FHKST03010200"
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice"

        all_output2 = []
        last_output1 = {}
        query_hour = "153000"  # 15:30부터 역순 조회 시작
        max_pages = 14  # 최대 14페이지 (30분 × 14 = 420분 > 390분)

        for page in range(max_pages):
            headers = self._get_headers(tr_id)
            params = {
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": stock_code,
                "FID_INPUT_HOUR_1": query_hour,
                "FID_PW_DATA_INCU_YN": "Y",
                "FID_ETC_CLS_CODE": ""
            }

            self._log_request("GET", url, headers, params=params)
            response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

            if response.status_code != 200:
                if page == 0:
                    raise Exception(f"분봉 데이터 조회 실패: {response.text}")
                break

            result = response.json()
            self._log_response("GET", url, response.status_code, result)

            if result.get("rt_cd") != "0":
                if page == 0:
                    return result  # 첫 페이지 실패 시 에러 그대로 반환
                break

            output2 = result.get("output2", [])
            if page == 0:
                last_output1 = result.get("output1", {})

            if not output2:
                break

            # 09:00 이전 데이터는 이전 날 데이터일 수 있으므로 제외 후 추가
            session_items = [
                item for item in output2
                if item.get("stck_cntg_hour", "") >= "090000"
            ]
            all_output2.extend(session_items)

            # 마지막 데이터의 시간을 다음 조회 기준으로 사용
            last_time = output2[-1].get("stck_cntg_hour", "")
            if not last_time or len(last_time) < 4:
                break

            # 09:00 이전 데이터까지 받았으면 종료
            if last_time <= "090000":
                break

            # 다음 페이지: 마지막 데이터 시간을 기준으로 조회
            query_hour = last_time

            # API 호출 간격 (초당 20회 제한 고려)
            _time.sleep(0.08)

        # 분봉 간격 집계 (interval > 1인 경우)
        if interval > 1 and all_output2:
            all_output2 = self._aggregate_minute_data(all_output2, interval)

        return {
            "rt_cd": "0",
            "output1": last_output1,
            "output2": all_output2
        }

    def _aggregate_minute_data(self, data: List[Dict], interval: int) -> List[Dict]:
        """분봉 데이터를 지정 간격으로 집계

        Args:
            data: 1분봉 데이터 리스트
            interval: 집계 간격 (분)

        Returns:
            집계된 분봉 데이터
        """
        if not data:
            return data

        # 시간순 정렬 (API는 역순이므로)
        sorted_data = sorted(data, key=lambda x: x.get("stck_cntg_hour", ""))

        # 페이징 중복 제거 (동일 체결 시간이 여러 페이지에 포함될 수 있음)
        seen_times: set = set()
        deduped: List[Dict] = []
        for item in sorted_data:
            t = item.get("stck_cntg_hour", "")
            if t not in seen_times:
                seen_times.add(t)
                deduped.append(item)
        sorted_data = deduped

        aggregated = []
        bucket = []

        def get_bucket_key(time_str: str) -> str:
            """시간을 interval 단위 버킷 키로 변환"""
            if len(time_str) < 4:
                return time_str
            hh = int(time_str[:2])
            mm = int(time_str[2:4])
            total_min = hh * 60 + mm
            bucket_min = (total_min // interval) * interval
            return f"{bucket_min // 60:02d}{bucket_min % 60:02d}00"

        current_key = None

        for item in sorted_data:
            time_str = item.get("stck_cntg_hour", "")
            if not time_str or len(time_str) < 4:
                continue

            key = get_bucket_key(time_str)

            if current_key is None:
                current_key = key

            if key != current_key:
                # 이전 버킷 집계
                if bucket:
                    aggregated.append(self._merge_candles(bucket, current_key))
                bucket = [item]
                current_key = key
            else:
                bucket.append(item)

        # 마지막 버킷
        if bucket:
            aggregated.append(self._merge_candles(bucket, current_key))

        return aggregated

    def _merge_candles(self, candles: List[Dict], time_key: str) -> Dict:
        """여러 캔들을 하나로 병합 (OHLCV)"""
        first = candles[0]
        highs = [int(c.get("stck_hgpr", 0)) for c in candles if int(c.get("stck_hgpr", 0)) > 0]
        lows  = [int(c.get("stck_lwpr", 0)) for c in candles if int(c.get("stck_lwpr", 0)) > 0]
        return {
            "stck_cntg_hour": time_key,
            "stck_oprc": first.get("stck_oprc", "0"),
            "stck_hgpr": str(max(highs)) if highs else "0",
            "stck_lwpr": str(min(lows))  if lows  else "0",
            "stck_prpr": candles[-1].get("stck_prpr", "0"),
            "cntg_vol": str(sum(int(c.get("cntg_vol", 0)) for c in candles)),
        }

    def get_volume_ranking(self) -> Dict:
        """거래량 순위 조회

        Returns:
            거래량 상위 종목 목록 (최대 30개)
        """
        tr_id = "FHPST01710000"
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/volume-rank"

        headers = self._get_headers(tr_id)
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",  # J: 주식, ETF, ETN 전체
            "FID_COND_SCR_DIV_CODE": "20171",  # 거래량 순위
            "FID_INPUT_ISCD": "0000",  # 전체
            "FID_DIV_CLS_CODE": "0",  # 0: 전체
            "FID_BLNG_CLS_CODE": "0",  # 소속 구분
            "FID_TRGT_CLS_CODE": "111111111",  # 대상 구분 (전체)
            "FID_TRGT_EXLS_CLS_CODE": "000000",  # 제외 구분
            "FID_INPUT_PRICE_1": "",  # 가격 범위 시작
            "FID_INPUT_PRICE_2": "",  # 가격 범위 종료
            "FID_VOL_CNT": "",  # 거래량 수
            "FID_INPUT_DATE_1": ""  # 조회 시작일
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"거래량 순위 조회 실패: {response.text}")

    def get_market_cap_ranking(self, top_n: int = 30) -> Dict:
        """시가총액 순위 조회

        Args:
            top_n: 조회할 상위 종목 수 (기본 30개)

        Returns:
            시가총액 상위 종목 목록
        """
        tr_id = "FHPST01740000"
        url = f"{self.base_url}/uapi/domestic-stock/v1/ranking/market-cap"

        headers = self._get_headers(tr_id)
        params = {
            "fid_cond_mrkt_div_code": "J",  # J: 주식
            "fid_cond_scr_div_code": "20174",
            "fid_input_iscd": "0000",  # 전체
            "fid_div_cls_code": "0",  # 0: 전체
            "fid_blng_cls_code": "0",
            "fid_trgt_cls_code": "0",
            "fid_trgt_exls_cls_code": "0",
            "fid_input_price_1": "",
            "fid_input_price_2": "",
            "fid_vol_cnt": "",
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            # 상위 N개만 반환
            if "output" in result:
                result["output"] = result["output"][:top_n]
            return result
        else:
            raise Exception(f"시가총액 순위 조회 실패: {response.text}")
    
    def get_fluctuation_ranking(self, top_n: int = 30, sort_code: int = 0) -> Dict:
        """등락률 순위 조회

        Args:
            top_n: 조회할 상위 종목 수 (기본 30개)

        Returns:
            등락률 상위 종목 목록
        """
        tr_id = "FHPST01700000"
        url = f"{self.base_url}/uapi/domestic-stock/v1/ranking/fluctuation"

        headers = self._get_headers(tr_id)
        params = {
            "fid_rsfl_rate2": "",  # 등락 비율2
            "fid_cond_mrkt_div_code": "J",  # 조건 시장 분류 코드
            "fid_cond_scr_div_code": "20170",  # 조건 화면 분류 코드
            "fid_input_iscd": "0000",  # 입력 종목코드
            "fid_rank_sort_cls_code": sort_code,  # 순위 정렬 구분 코드 (0: 상승율순)
            "fid_input_cnt_1": "0",  # 입력 수1
            "fid_prc_cls_code": "1",  # 가격 구분 코드
            "fid_input_price_1": "",  # 입력 가격1
            "fid_input_price_2": "",  # 입력 가격2
            "fid_vol_cnt": "",  # 거래량 수
            "fid_trgt_cls_code": "0",  # 대상 구분 코드
            "fid_trgt_exls_cls_code": "0",  # 대상 제외 구분 코드
            "fid_div_cls_code": "0",  # 분류 구분 코드
            "fid_rsfl_rate1": ""  # 등락 비율1
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            # 상위 N개만 반환
            if "output" in result:
                result["output"] = result["output"][:top_n]
            return result
        else:
            raise Exception(f"등락률 순위 조회 실패: {response.text}")

    def get_order_history(self) -> Dict:
        """주문 내역 조회"""
        tr_id = self._trading_tr_id("TTTC8001R")
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-daily-ccld"

        headers = self._get_headers(tr_id)
        params = {
            "CANO": self.account_number,
            "ACNT_PRDT_CD": self.account_product_code,
            "INQR_STRT_DT": (datetime.now() - timedelta(days=30)).strftime("%Y%m%d"),
            "INQR_END_DT": datetime.now().strftime("%Y%m%d"),
            "SLL_BUY_DVSN_CD": "00",
            "INQR_DVSN": "00",
            "PDNO": "",
            "CCLD_DVSN": "00",
            "ORD_GNO_BRNO": "",
            "ODNO": "",
            "INQR_DVSN_3": "00",
            "INQR_DVSN_1": "",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": ""
        }

        self._log_request("GET", url, headers, params=params)
        response = self.session.get(url, headers=headers, params=params, timeout=self._default_timeout)

        result = response.json() if response.status_code == 200 else {"error": response.text}
        self._log_response("GET", url, response.status_code, result)

        if response.status_code == 200:
            return result
        else:
            raise Exception(f"주문 내역 조회 실패: {response.text}")
        


@lru_cache()
def get_kis_client() -> KISAPIClient:
    """KIS API 클라이언트 싱글톤"""
    from app.config import get_settings

    settings = get_settings()

    return KISAPIClient(
        app_key=getattr(settings, 'kis_app_key', ''),
        app_secret=getattr(settings, 'kis_app_secret', ''),
        account_number=getattr(settings, 'kis_account_number', ''),
        account_product_code=getattr(settings, 'kis_account_product_code', '01'),
        base_url=getattr(settings, 'kis_base_url', 'https://openapi.koreainvestment.com:9443'),
        use_mock=getattr(settings, 'kis_use_mock', True),
        cust_type=getattr(settings, 'kis_cust_type', "P")
    )
