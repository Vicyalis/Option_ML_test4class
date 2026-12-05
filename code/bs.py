# -*- coding: utf-8 -*-
"""Black-Scholes：价格、解析 Greeks、隐含波动率反解。全部支持 numpy 向量化。"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

SQRT2PI = np.sqrt(2 * np.pi)


def _d12(S, K, T, r, q, sig):
    sig = np.maximum(sig, 1e-8)
    v = sig * np.sqrt(T)
    d1 = (np.log(np.divide(S, K)) + (r - q + 0.5 * sig ** 2) * T) / v
    return d1, d1 - v


def norm_cdf(x):
    return norm.cdf(x)


def norm_pdf(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def price(S, K, T, r, q, sig, cp):
    """cp: 'C' or 'P'。返回期权理论价。"""
    d1, d2 = _d12(S, K, T, r, q, sig)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    call = S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
    put = K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)
    cp = np.asarray(cp)
    return np.where(cp == "C", call, put)


def greeks(S, K, T, r, q, sig, cp):
    """返回 delta/gamma/vega/theta/rho，量纲与上交所官方一致（vega 为每 1.0 波动率，theta 为每年）。"""
    d1, d2 = _d12(S, K, T, r, q, sig)
    sqT = np.sqrt(T)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    pdf = norm_pdf(d1)
    delta_c = disc_q * norm_cdf(d1)
    delta_p = delta_c - disc_q
    gamma = disc_q * pdf / (S * sig * sqT)
    vega = S * disc_q * sqT * pdf
    theta_c = (-S * disc_q * pdf * sig / (2 * sqT)
               - r * K * disc_r * norm_cdf(d2) + q * S * disc_q * norm_cdf(d1))
    theta_p = (-S * disc_q * pdf * sig / (2 * sqT)
               + r * K * disc_r * norm_cdf(-d2) - q * S * disc_q * norm_cdf(-d1))
    rho_c = K * T * disc_r * norm_cdf(d2)
    rho_p = -K * T * disc_r * norm_cdf(-d2)
    isC = np.asarray(cp) == "C"
    return dict(delta=np.where(isC, delta_c, delta_p),
                gamma=np.abs(gamma),
                vega=vega,
                theta=np.where(isC, theta_c, theta_p),
                rho=np.where(isC, rho_c, rho_p))


def implied_vol(p, S, K, T, r, q, cp, lo=1e-4, hi=5.0):
    """单个合约的 IV 反解（Brent）。价格低于内在价值或无解时返回 nan。"""
    S, K, T = float(S), float(K), float(T)
    intrinsic = max(0.0, (S * np.exp(-q * T) - K * np.exp(-r * T)) if cp == "C"
                    else (K * np.exp(-r * T) - S * np.exp(-q * T)))
    if not np.isfinite(p) or p <= intrinsic + 1e-10 or T <= 0:
        return np.nan
    f = lambda s: float(price(S, K, T, r, q, s, cp)) - p
    try:
        if f(lo) * f(hi) > 0:
            return np.nan
        return brentq(f, lo, hi, maxiter=200, xtol=1e-10)
    except Exception:
        return np.nan
