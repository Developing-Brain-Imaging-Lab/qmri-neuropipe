import numpy as np

def _safe_exp(numerator, denominator):
    """Safely compute exp(-numerator/denominator) handling zeros."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.exp(-numerator / denominator)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

def synthetic_se(t1_map, t2_map, m0_map, tr, te):
    """
    Generate synthetic Spin Echo (SE) signal.
    """
    e1 = _safe_exp(tr, t1_map)
    e2 = _safe_exp(te, t2_map)
    return m0_map * (1 - e1) * e2

def synthetic_spgr(t1_map, m0_map, tr, fa_deg):
    """
    Generate synthetic Spoiled Gradient Recalled Echo (SPGR/FLASH) signal.
    """
    fa_rad = np.radians(fa_deg)
    e1 = _safe_exp(tr, t1_map)
    
    num = (1 - e1) * np.sin(fa_rad)
    den = 1 - e1 * np.cos(fa_rad)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        signal = m0_map * (num / den)
    return np.nan_to_num(signal, nan=0.0)

def synthetic_ir(t1_map, t2_map, m0_map, tr, te, ti):
    """
    Generate synthetic Inversion Recovery (IR) signal (magnitude).

    S = M0 * |1 - 2 exp(-TI/T1) + exp(-TR/T1)| * exp(-TE/T2)

    ``t2_map`` may be ``None``: T2 decay is then ignored (exp(-TE/T2) = 1).
    """
    e_ti = _safe_exp(ti, t1_map)
    e_tr = _safe_exp(tr, t1_map)
    e_te = 1.0 if t2_map is None else _safe_exp(te, t2_map)

    return m0_map * np.abs(1 - 2*e_ti + e_tr) * e_te

def synthetic_flair(t1_map, t2_map, m0_map, tr, te, ti):
    """
    Generate synthetic Fluid-Attenuated IR (FLAIR).
    Identical equation to IR, but parameterized differently in UI usually.
    """
    return synthetic_ir(t1_map, t2_map, m0_map, tr, te, ti)

def synthetic_ssfp(t1_map, t2_map, m0_map, tr, fa_deg):
    """
    Generate synthetic Steady-State Free Precession (bSSFP / TrueFISP) signal.
    """
    fa_rad = np.radians(fa_deg)
    e1 = _safe_exp(tr, t1_map)
    e2 = _safe_exp(tr, t2_map)
    
    num = (1 - e1) * np.sin(fa_rad)
    den = 1 - (e1 - e2)*np.cos(fa_rad) - e1*e2
    
    with np.errstate(divide='ignore', invalid='ignore'):
        signal = m0_map * (num / den)
        
    return np.nan_to_num(signal, nan=0.0)

def mprage_timing(tr, ti, echo_spacing, n_readout):
    """Delays of one MPRAGE cycle: inversion → TA → readout train → TB → next inversion.

    ``ti`` is the time from inversion to the centre of k-space, reached halfway
    through a linearly ordered train of ``n_readout`` pulses spaced
    ``echo_spacing`` apart; ``tr`` is the time between inversions.
    Returns ``(ta, tb)``; raises ``ValueError`` when the timing is impossible.
    """
    train = n_readout * echo_spacing
    ta = ti - 0.5 * train
    tb = tr - ta - train
    if n_readout < 1 or echo_spacing <= 0:
        raise ValueError("MPRAGE needs at least one readout pulse and a positive echo spacing.")
    if ta < 0:
        raise ValueError(f"TI must be at least half the readout train ({0.5 * train:g}).")
    if tb < 0:
        raise ValueError(f"TR must be at least TI + half the readout train ({ti + 0.5 * train:g}).")
    return ta, tb


def synthetic_mprage(t1_map, m0_map, tr, ti, fa_deg, echo_spacing=7.0, n_readout=176, inversion_efficiency=1.0):
    """
    Generate synthetic MPRAGE signal at the centre of k-space (magnitude).

    Steady-state magnetization-prepared gradient-echo model (Deichmann et al.,
    NeuroImage 2000; the single-inversion case of Marques et al., NeuroImage
    2010). Each cycle: inversion, delay TA, ``n_readout`` excitations of
    ``fa_deg`` spaced ``echo_spacing``, delay TB. The signal is
    ``sin(fa) * Mz`` just before the centre excitation (linear ordering),
    with Mz solved for the periodic steady state. T2* decay is ignored.

    tr: time between inversions; ti: inversion to k-space centre.
    """
    ta, tb = mprage_timing(tr, ti, echo_spacing, n_readout)
    fa = np.radians(fa_deg)
    t1 = np.asarray(t1_map, dtype=np.float64)
    m0 = np.asarray(m0_map, dtype=np.float64)

    e1 = _safe_exp(echo_spacing, t1)          # relaxation between readout pulses
    ea = _safe_exp(ta, t1)
    eb = _safe_exp(tb, t1)
    q = np.cos(fa) * e1                       # per-pulse recursion factor
    with np.errstate(divide="ignore", invalid="ignore"):
        mstar = m0 * (1 - e1) / (1 - q)       # readout-train steady state
    mstar = np.nan_to_num(mstar, nan=0.0)

    centre = n_readout // 2
    qn = q ** n_readout
    qc = q ** centre
    # Mz before inversion, x, must repeat each cycle:
    #   after inversion:      -eff * x
    #   after TA:             m0 - (m0 + eff*x) * ea                    = m2
    #   after the train:      mstar + (m2 - mstar) * qn                 = m3
    #   after TB:             m0 - (m0 - m3) * eb                       = x
    # Solve the linear equation for x.
    eff = inversion_efficiency
    m2_const = m0 * (1 - ea)                  # m2 = m2_const - eff * ea * x
    m3_const = mstar * (1 - qn) + m2_const * qn
    m3_slope = -eff * ea * qn
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (m0 * (1 - eb) + m3_const * eb) / (1 - m3_slope * eb)
    x = np.nan_to_num(x, nan=0.0)
    m2 = m2_const - eff * ea * x
    mz_centre = mstar + (m2 - mstar) * qc
    return np.abs(mz_centre * np.sin(fa))

def synthetic_dwi(d_map, s0_map, bval):
    """
    Generate simple ADC-based synthetic diffusion signal.
    """
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        e_b = np.exp(-bval * d_map)
    signal = s0_map * e_b
    return np.nan_to_num(signal, nan=0.0)
