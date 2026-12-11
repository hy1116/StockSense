import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { getNewsSentimentTrend } from '../services/api'
import { useTheme } from '../contexts/ThemeContext'
import './NewsSentimentTrend.css'

// 국내 증시 관례: 상승/긍정 = 빨강, 하락/부정 = 파랑, 중립 = 회색 (diverging 중간값)
const SERIES = [
  { key: 'negative', label: '부정', color: '#3b82f6' },
  { key: 'neutral', label: '중립', color: '#6b7280' },
  { key: 'positive', label: '긍정', color: '#ef4444' },
]
// 테마별 차트 잉크 (막대 사이 2px 간격은 카드 배경색 선으로 표현)
const INK = {
  dark: { surface: '#141414', grid: 'rgba(255,255,255,0.05)', tick: 'rgba(255,255,255,0.45)', legend: 'rgba(255,255,255,0.6)', cursor: 'rgba(255,255,255,0.04)' },
  light: { surface: '#ffffff', grid: 'rgba(17,24,39,0.08)', tick: 'rgba(17,24,39,0.5)', legend: 'rgba(17,24,39,0.65)', cursor: 'rgba(17,24,39,0.04)' },
}
const DAYS = 14

const formatDay = (iso) => {
  const [, m, d] = iso.split('-')
  return `${Number(m)}/${Number(d)}`
}

function TrendTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload
  const total = row.positive + row.negative + row.neutral
  return (
    <div className="nst-tooltip">
      <div className="nst-tooltip-title">{label} · {total}건</div>
      {[...SERIES].reverse().map(s => (
        <div key={s.key} className="nst-tooltip-row">
          <span className="nst-swatch" style={{ background: s.color }} />
          <span className="nst-tooltip-label">{s.label}</span>
          <span className="nst-tooltip-value">{row[s.key]}</span>
        </div>
      ))}
    </div>
  )
}

function NewsSentimentTrend({ stockCode }) {
  const { theme } = useTheme()
  const ink = INK[theme] || INK.dark
  const { data, isLoading, isError } = useQuery({
    queryKey: ['newsSentimentTrend', stockCode, DAYS],
    queryFn: () => getNewsSentimentTrend(stockCode, DAYS),
    staleTime: 5 * 60_000,
    enabled: !!stockCode,
  })

  if (isLoading) return <div className="nst-skeleton" />
  if (isError || !data) return null

  const rows = data.daily.map(d => ({ ...d, day: formatDay(d.date) }))
  const totals = rows.reduce(
    (acc, r) => ({
      positive: acc.positive + r.positive,
      negative: acc.negative + r.negative,
      neutral: acc.neutral + r.neutral,
    }),
    { positive: 0, negative: 0, neutral: 0 },
  )
  const total = totals.positive + totals.negative + totals.neutral
  if (total === 0) return null

  return (
    <div className="nst">
      <div className="nst-header">
        <span className="nst-title">최근 {DAYS}일 뉴스 감성</span>
        <span className="nst-summary">
          긍정 <b>{totals.positive}</b> · 중립 <b>{totals.neutral}</b> · 부정 <b>{totals.negative}</b>
        </span>
      </div>
      <div className="nst-chart" role="img" aria-label={`최근 ${DAYS}일 뉴스 감성: 긍정 ${totals.positive}건, 중립 ${totals.neutral}건, 부정 ${totals.negative}건`}>
        <ResponsiveContainer width="100%" height={160}>
          <BarChart data={rows} margin={{ top: 4, right: 4, bottom: 0, left: -24 }} barCategoryGap="25%">
            <CartesianGrid vertical={false} stroke={ink.grid} />
            <XAxis
              dataKey="day"
              tick={{ fill: ink.tick, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              interval="preserveStartEnd"
              minTickGap={12}
            />
            <YAxis
              allowDecimals={false}
              tick={{ fill: ink.tick, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip content={<TrendTooltip />} cursor={{ fill: ink.cursor }} />
            <Legend
              iconType="circle"
              iconSize={8}
              wrapperStyle={{ fontSize: 12, color: ink.legend }}
            />
            {SERIES.map((s, i) => (
              <Bar
                key={s.key}
                dataKey={s.key}
                name={s.label}
                stackId="sentiment"
                fill={s.color}
                stroke={ink.surface}
                strokeWidth={2}
                radius={i === SERIES.length - 1 ? [4, 4, 0, 0] : 0}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

export default NewsSentimentTrend
