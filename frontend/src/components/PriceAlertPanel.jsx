import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { createPriceAlert, deletePriceAlert, getPriceAlerts, resetPriceAlert } from '../services/api'
import { ALERT_CONDITIONS, describeAlert, isRateCondition } from '../utils/priceAlert'
import './PriceAlertPanel.css'

export const PRICE_ALERTS_QUERY_KEY = ['priceAlerts']

/**
 * 종목 상세의 가격 알림 패널
 *
 * pickedPrice: 차트에서 클릭한 가격 { price, nonce } — 바뀌면 입력값을 채운다
 */
function PriceAlertPanel({ stockCode, stockName, currentPrice, pickedPrice }) {
  const queryClient = useQueryClient()
  const [condition, setCondition] = useState('above')
  const [value, setValue] = useState('')
  const [error, setError] = useState(null)

  const { data: allAlerts = [], isLoading } = useQuery({
    queryKey: PRICE_ALERTS_QUERY_KEY,
    queryFn: getPriceAlerts,
    staleTime: 30_000,
  })
  const alerts = allAlerts.filter(a => a.stock_code === stockCode)

  // 차트 클릭 → 현재가보다 높으면 '이상', 낮으면 '이하'로 채움
  useEffect(() => {
    if (!pickedPrice?.price) return
    setCondition(currentPrice && pickedPrice.price < currentPrice ? 'below' : 'above')
    setValue(String(pickedPrice.price))
    setError(null)
  }, [pickedPrice, currentPrice])

  const invalidate = () => queryClient.invalidateQueries({ queryKey: PRICE_ALERTS_QUERY_KEY })

  const createMutation = useMutation({
    mutationFn: ({ condition, target }) => createPriceAlert(stockCode, stockName, condition, target),
    onSuccess: () => {
      setValue('')
      setError(null)
      invalidate()
    },
    onError: (err) => {
      const detail = err.response?.data?.detail
      setError(Array.isArray(detail) ? detail[0]?.msg : detail || '알림 등록에 실패했습니다')
    },
  })
  const deleteMutation = useMutation({ mutationFn: deletePriceAlert, onSuccess: invalidate })
  const resetMutation = useMutation({ mutationFn: resetPriceAlert, onSuccess: invalidate })

  const isRate = isRateCondition(condition)
  const unit = ALERT_CONDITIONS.find(c => c.value === condition)?.unit

  const handleSubmit = (e) => {
    e.preventDefault()
    const target = Number(value)
    if (!Number.isFinite(target) || target <= 0) {
      setError(isRate ? '0보다 큰 등락률(%)을 입력해주세요' : '0보다 큰 가격을 입력해주세요')
      return
    }
    if (isRate && target > 30) {
      setError('등락률 알림은 30% 이하로 설정해주세요')
      return
    }
    createMutation.mutate({ condition, target })
  }

  return (
    <div className="pa-panel">
      <form className="pa-form" onSubmit={handleSubmit}>
        <select
          className="pa-select"
          value={condition}
          onChange={(e) => {
            setCondition(e.target.value)
            setValue('')
            setError(null)
          }}
        >
          {ALERT_CONDITIONS.map(c => (
            <option key={c.value} value={c.value}>{c.label}</option>
          ))}
        </select>
        <div className="pa-input-wrap">
          <input
            className="pa-input"
            type="number"
            inputMode="decimal"
            min="0"
            step={isRate ? '0.1' : '1'}
            placeholder={isRate ? '예: 5' : currentPrice ? String(currentPrice) : '목표가'}
            value={value}
            onChange={(e) => setValue(e.target.value)}
          />
          <span className="pa-unit">{unit}</span>
        </div>
        <button type="submit" className="sd-btn-primary pa-submit" disabled={createMutation.isPending}>
          {createMutation.isPending ? '등록 중...' : '알림 추가'}
        </button>
      </form>
      <p className="pa-hint">
        {isRate
          ? '당일 등락률 기준입니다. 예: 5 입력 시 ' + (condition === 'rate_above' ? '+5% 이상' : '-5% 이하') + '이면 알림'
          : '차트를 클릭하면 그 가격이 입력됩니다'}
      </p>
      {error && <p className="pa-error">{error}</p>}

      <div className="pa-list">
        {isLoading ? (
          <p className="sd-loading-text">알림을 불러오는 중...</p>
        ) : alerts.length === 0 ? (
          <p className="sd-empty">등록된 알림이 없습니다.</p>
        ) : (
          alerts.map(alert => (
            <div key={alert.id} className={`pa-item ${alert.is_triggered ? 'triggered' : ''}`}>
              <div className="pa-item-body">
                <span className="pa-item-cond">{describeAlert(alert)}</span>
                {alert.is_triggered ? (
                  <span className="pa-item-status triggered">
                    발동됨 · {Number(alert.triggered_price).toLocaleString()}원
                  </span>
                ) : (
                  <span className="pa-item-status">대기 중</span>
                )}
              </div>
              <div className="pa-item-actions">
                {alert.is_triggered && (
                  <button
                    className="sd-btn-text edit"
                    onClick={() => resetMutation.mutate(alert.id)}
                    disabled={resetMutation.isPending}
                  >
                    다시 켜기
                  </button>
                )}
                <button
                  className="sd-btn-text delete"
                  onClick={() => deleteMutation.mutate(alert.id)}
                  disabled={deleteMutation.isPending}
                >
                  삭제
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export default PriceAlertPanel
