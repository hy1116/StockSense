import { useEffect, useState, useCallback } from 'react'
import { Link } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { PRICE_ALERT_STREAM_URL } from '../services/api'
import { describeAlert } from '../utils/priceAlert'
import { PRICE_ALERTS_QUERY_KEY } from './PriceAlertPanel'
import './AlertNotifier.css'

const TOAST_DURATION_MS = 10_000
const MAX_TOASTS = 4

/**
 * 가격 알림 발동을 SSE로 받아 화면 우측 하단에 토스트로 표시
 * (EventSource는 끊기면 자동 재연결)
 */
function AlertNotifier({ enabled }) {
  const queryClient = useQueryClient()
  const [toasts, setToasts] = useState([])

  const dismiss = useCallback((id) => {
    setToasts(prev => prev.filter(t => t.id !== id))
  }, [])

  useEffect(() => {
    if (!enabled || typeof EventSource === 'undefined') return

    const source = new EventSource(PRICE_ALERT_STREAM_URL, { withCredentials: true })

    source.addEventListener('alert', (e) => {
      let event
      try {
        event = JSON.parse(e.data)
      } catch {
        return
      }
      const id = `${event.alert_id}-${event.triggered_at}`
      setToasts(prev => [{ id, ...event }, ...prev.filter(t => t.id !== id)].slice(0, MAX_TOASTS))
      setTimeout(() => dismiss(id), TOAST_DURATION_MS)
      queryClient.invalidateQueries({ queryKey: PRICE_ALERTS_QUERY_KEY })
    })

    return () => source.close()
  }, [enabled, queryClient, dismiss])

  if (toasts.length === 0) return null

  return (
    <div className="an-stack" role="status" aria-live="polite">
      {toasts.map(t => (
        <div key={t.id} className="an-toast">
          <div className="an-icon" aria-hidden="true">🔔</div>
          <div className="an-body">
            <Link to={`/stock/${t.stock_code}`} className="an-title" onClick={() => dismiss(t.id)}>
              {t.stock_name || t.stock_code} 알림 발동
            </Link>
            <span className="an-desc">
              {describeAlert({ condition: t.condition, target_price: t.target_price })} 조건 충족
            </span>
            <span className="an-price">
              현재가 {Number(t.triggered_price).toLocaleString()}원
              {t.change_rate != null && (
                <span className={t.change_rate > 0 ? 'up' : t.change_rate < 0 ? 'down' : ''}>
                  {' '}({t.change_rate > 0 ? '+' : ''}{Number(t.change_rate).toFixed(2)}%)
                </span>
              )}
            </span>
          </div>
          <button className="an-close" onClick={() => dismiss(t.id)} aria-label="닫기">×</button>
        </div>
      ))}
    </div>
  )
}

export default AlertNotifier
