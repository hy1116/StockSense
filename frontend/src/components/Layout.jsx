import { Outlet, Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'
import { useTheme } from '../contexts/ThemeContext'
import MarketTicker from './MarketTicker'
import AlertNotifier from './AlertNotifier'
import './Layout.css'

function Layout() {
  const navigate = useNavigate()
  const { isLoggedIn, user, logout } = useAuth()
  const { isDark, toggleTheme } = useTheme()

  const handleLogout = () => {
    logout()
    navigate('/')
  }

  return (
    <div className="layout">
      <header className="header">
        <div className="header-content">
          <h1 className="logo"><Link to="/">StockSense</Link></h1>
          <nav className="nav">
            {/* <Link to="/">홈</Link>
            {isLoggedIn && <Link to="/portfolio">포트폴리오</Link>}
            <Link to="/prediction">예측</Link> */}
          </nav>
          <div className="auth-section">
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleTheme}
              aria-label={isDark ? '라이트 모드로 전환' : '다크 모드로 전환'}
              title={isDark ? '라이트 모드' : '다크 모드'}
            >
              {isDark ? '☀️' : '🌙'}
            </button>
            {isLoggedIn ? (
              <>
                <span className="account-info">{user?.accountNo}</span>
                <button onClick={handleLogout} className="auth-button logout">
                  로그아웃
                </button>
              </>
            ) : (
              <Link to="/login" className="auth-button login">
                로그인
              </Link>
            )}
          </div>
        </div>
      </header>
      <MarketTicker />
      <main className="main-content">
        <Outlet />
      </main>
      <AlertNotifier enabled={isLoggedIn} />
      <footer className="footer">
        <p>&copy; 2026 StockSense. All rights reserved.</p>
      </footer>
    </div>
  )
}

export default Layout
