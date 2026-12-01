"""Implementation of the published formulas of the AREP PD Calculator (Fresenius Medical Care).

Source: PD Calculator Instructions for Use and References, Version 2.3 (08/2025),
"PD Calculator Formulas and References" (pp. 6-7):
  BSA (Du Bois) = 0.007184 x H^0.725 x W^0.425
  V (Diaz-Buxo)  women -7.73 + 22.72 x BSA; men -8.46 + 25.47 x BSA
  Kt/V_dialysis = sum of Kt/V_per exchange x (number of exchanges) x 7
  Kt/V_per exchange = RT x (Fill + QFT) / V
  QFT = Exchange time / Total treatment time x UF (L)
  Daytime (ambulatory): RT = [QFT + Fill x (1 - exp(-KoA / DV x Te))] / (QFT + Fill)
        DV = Fill + QFT; Te = Exchange time x 60 - 5.5 x Fill
        KoA = [-ln(5/9) x 2.0 / (60 x Pt50Ur) - 0.0037 x 2] + 0.0037 x Fill
  Night-time (supine): RT = [QFT + Fill x (1 - exp(-KoA / MV x tc))] / (QFT + Fill)
        MV = Fill + 0.5 x QFT; tc = Exchange time x 60; KoA = -ln(0.5) x Fill / (60 x Pt50Ur)
  Pt50Ur: Low 2.80, Low-Average 2.25, Average 1.60, High-Average 1.10, High 0.50
Accepted inputs (p. 2): age 22-120 years, height 141-196 cm, weight 38-160 kg, UF 0-5 L.
"""
from __future__ import annotations

import numpy as np

PT50 = {"Low": 2.80, "Low Average": 2.25, "Average": 1.60, "High Average": 1.10, "High": 0.50}
LIMITS = {"age": (22, 120), "height": (141, 196), "weight": (38, 160), "uf": (0, 5)}


def bsa(h, w):
    return 0.007184 * h ** 0.725 * w ** 0.425


def urea_v(male, h, w):
    b = bsa(h, w)
    return -8.46 + 25.47 * b if male else -7.73 + 22.72 * b


def per_exchange(fill, t_h, qft, pt50, supine):
    """Kt/V x V of one exchange (i.e. urea cleared, L). fill in L, t_h in hours."""
    if fill <= 0:
        return 0.0
    if supine:
        mv = fill + 0.5 * qft
        koa = -np.log(0.5) * fill / (60 * pt50)
        rt = (qft + fill * (1 - np.exp(-koa / mv * t_h * 60))) / (qft + fill)
    else:
        dv = fill + qft
        te = t_h * 60 - 5.5 * fill
        koa = (-np.log(5 / 9) * 2.0 / (60 * pt50) - 0.0037 * 2) + 0.0037 * fill
        rt = (qft + fill * (1 - np.exp(-koa / dv * te))) / (qft + fill)
    return rt * (fill + qft)


def arep_ktv(male, h, w, transport, exchanges, uf_l):
    """exchanges: [(fill_L, time_h, n, supine), ...]; returns weekly peritoneal Kt/V."""
    v = urea_v(male, h, w)
    pt50 = PT50[transport]
    total_t = sum(t * n for _, t, n, _ in exchanges if n > 0)
    kt = 0.0
    for fill, t, n, supine in exchanges:
        if n <= 0:
            continue
        qft = t / total_t * uf_l
        kt += per_exchange(fill, t, qft, pt50, supine) * n
    return kt * 7 / v


def in_limits(age, h, w, uf_l):
    return (LIMITS["age"][0] <= age <= LIMITS["age"][1] and LIMITS["height"][0] <= h <= LIMITS["height"][1]
            and LIMITS["weight"][0] <= w <= LIMITS["weight"][1] and LIMITS["uf"][0] <= uf_l <= LIMITS["uf"][1])
