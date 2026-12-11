"""
알림 발동 이벤트 → 브라우저 실시간 전달 (SSE)

동작 흐름:
    1. Kafka topic `price-alert-triggered` 구독 (프로세스마다 고유 group_id → 모든 인스턴스가 전체 이벤트 수신)
    2. 이벤트의 user_id로 해당 사용자의 SSE 연결 큐에 전달
    3. /api/alerts/stream 엔드포인트가 큐를 읽어 브라우저로 전송
"""
import asyncio
import logging
import os
import socket
from collections import defaultdict

from app.config import get_settings
from app.services.kafka_client import make_consumer

logger = logging.getLogger(__name__)
settings = get_settings()

_QUEUE_MAX = 100

# user_id → 연결된 SSE 클라이언트 큐들 (탭 여러 개 가능)
_subscribers: dict[int, set[asyncio.Queue]] = defaultdict(set)


def subscribe(user_id: int) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX)
    _subscribers[user_id].add(queue)
    return queue


def unsubscribe(user_id: int, queue: asyncio.Queue) -> None:
    queues = _subscribers.get(user_id)
    if not queues:
        return
    queues.discard(queue)
    if not queues:
        _subscribers.pop(user_id, None)


def publish(event: dict) -> int:
    """이벤트를 해당 사용자의 모든 연결에 전달. 전달된 연결 수 반환"""
    user_id = event.get("user_id")
    delivered = 0
    for queue in list(_subscribers.get(user_id, ())):
        try:
            queue.put_nowait(event)
            delivered += 1
        except asyncio.QueueFull:
            logger.warning(f"[Notifier] queue full, dropping event for user={user_id}")
    return delivered


async def run_alert_notifier():
    """발동 이벤트 컨슈머 루프 (앱 시작 시 백그라운드 태스크로 실행)"""
    retry_delay = 5
    max_retry_delay = 120
    # 인스턴스별 고유 그룹: 여러 레플리카가 각자 모든 이벤트를 받아 자기 SSE 연결에 전달
    group_id = f"alert-notifier-{socket.gethostname()}-{os.getpid()}"

    while True:
        consumer = make_consumer(
            topics=[settings.kafka_alert_triggered_topic],
            group_id=group_id,
        )
        try:
            await consumer.start()
            logger.info(f"Alert notifier started → topic: {settings.kafka_alert_triggered_topic}")
            retry_delay = 5

            try:
                async for msg in consumer:
                    if isinstance(msg.value, dict):
                        publish(msg.value)
            except asyncio.CancelledError:
                logger.info("Alert notifier cancelled")
                return
            finally:
                await consumer.stop()

        except asyncio.CancelledError:
            return

        except Exception as e:
            logger.warning(f"Alert notifier failed to connect (retry in {retry_delay}s): {e}")
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, max_retry_delay)
