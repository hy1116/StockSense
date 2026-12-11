// 가격 알림 공용 헬퍼

export const ALERT_CONDITIONS = [
  { value: 'above', label: '가격 이상', unit: '원' },
  { value: 'below', label: '가격 이하', unit: '원' },
  { value: 'rate_above', label: '등락률 +N% 이상', unit: '%' },
  { value: 'rate_below', label: '등락률 -N% 이하', unit: '%' },
]

export const isRateCondition = (condition) =>
  condition === 'rate_above' || condition === 'rate_below'

// 알림 조건을 사람이 읽는 문장으로
export const describeAlert = ({ condition, target_price }) => {
  const value = Number(target_price)
  switch (condition) {
    case 'above':
      return `${value.toLocaleString()}원 이상`
    case 'below':
      return `${value.toLocaleString()}원 이하`
    case 'rate_above':
      return `등락률 +${value}% 이상`
    case 'rate_below':
      return `등락률 -${value}% 이하`
    default:
      return `${condition} ${value}`
  }
}

// 국내 주식 호가 단위로 반올림
export const roundToTick = (price) => {
  if (!Number.isFinite(price) || price <= 0) return null
  const tick =
    price < 2000 ? 1
      : price < 5000 ? 5
        : price < 20000 ? 10
          : price < 50000 ? 50
            : price < 200000 ? 100
              : price < 500000 ? 500
                : 1000
  return Math.round(price / tick) * tick
}
