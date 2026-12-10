"""Outils d'analyse vibroacoustique d'une chaîne de traction asynchrone.

Module commun au script ``make_figures.py`` et au notebook : tous les chiffres
cités dans le rapport et la présentation sont calculés par ces fonctions.

Conventions
-----------
* ``i`` : courant d'une phase statorique [A]
* ``v`` : vibration radiale du stator (accélération, supposée en m/s²)
* ``s`` : pression acoustique près du groupe (supposée en Pa)

Les unités de ``v`` et ``s`` ne sont pas précisées dans le sujet ; elles sont
cohérentes avec un accéléromètre et un microphone étalonnés.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat
from scipy.linalg import solve_toeplitz

# --------------------------------------------------------------------------
# Paramètres du banc (sujet) et de l'analyse
# --------------------------------------------------------------------------
FS = 25_600            # fréquence d'échantillonnage [Hz]
OMEGA_SETPOINT = 95.0  # consigne de vitesse [rad/s]
POLE_PAIRS = 2         # nombre de paires de pôles
F_PWM = 5_000.0        # fréquence de découpage MLI nominale [Hz]
NPERSEG = 8_192        # taille des blocs de Welch -> résolution 3,125 Hz
WIENER_TAPS = 2_048    # longueur du filtre de Wiener RIF causal (80 ms)

STRATEGIES = ("pwm", "hyst")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# --------------------------------------------------------------------------
# Chargement
# --------------------------------------------------------------------------
def load_strategy(strategy: str, data_dir: Path | str = DATA_DIR) -> dict:
    """Charge ``pwm.mat`` ou ``hyst.mat`` et renvoie i, v, s (vecteurs 1-D)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"stratégie inconnue : {strategy!r}")
    mat = loadmat(Path(data_dir) / f"{strategy}.mat")
    fs = float(mat["fs"].squeeze())
    if fs != FS:
        raise ValueError(f"fs inattendue dans {strategy}.mat : {fs}")
    return {
        "i": mat[f"i{strategy}"].ravel().astype(float),
        "v": mat[f"v{strategy}"].ravel().astype(float),
        "s": mat[f"s{strategy}"].ravel().astype(float),
    }


def load_all(data_dir: Path | str = DATA_DIR) -> dict:
    return {st: load_strategy(st, data_dir) for st in STRATEGIES}


# --------------------------------------------------------------------------
# Estimation spectrale
# --------------------------------------------------------------------------
def psd(x: np.ndarray, nperseg: int = NPERSEG, fs: float = FS):
    """DSP de Welch (fenêtre de Hann, recouvrement 50 %, signal centré)."""
    return signal.welch(x - np.mean(x), fs, window="hann",
                        nperseg=nperseg, noverlap=nperseg // 2)


def coherence(x: np.ndarray, y: np.ndarray, nperseg: int = NPERSEG,
              fs: float = FS):
    """Cohérence quadratique moyenne de Welch (mêmes paramètres que psd)."""
    return signal.coherence(x - np.mean(x), y - np.mean(y), fs, window="hann",
                            nperseg=nperseg, noverlap=nperseg // 2)


def band_power(f: np.ndarray, pxx: np.ndarray, fmin: float, fmax: float) -> float:
    """Puissance contenue dans [fmin, fmax[ (intégrale de la DSP)."""
    m = (f >= fmin) & (f < fmax)
    return float(np.sum(pxx[m]) * (f[1] - f[0]))


def peak_frequency(x: np.ndarray, fmin: float, fmax: float,
                   zero_pad: int = 8, fs: float = FS) -> float:
    """Fréquence du maximum spectral dans [fmin, fmax].

    TFD de tout l'enregistrement (résolution 0,1 Hz) avec fenêtre de Hann et
    bourrage de zéros pour interpoler la position du pic.
    """
    x = x - np.mean(x)
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n), zero_pad * n))
    f = np.fft.rfftfreq(zero_pad * n, 1 / fs)
    m = (f >= fmin) & (f <= fmax)
    return float(f[m][np.argmax(spec[m])])


@dataclass
class Frequencies:
    """Fréquences caractéristiques mesurées sur les signaux."""
    f_s: float   # fréquence électrique (fondamental du courant)
    f_r: float   # fréquence de rotation (raie vibratoire la plus proche de f_s/p)

    @property
    def f_sync(self) -> float:
        return self.f_s / POLE_PAIRS

    @property
    def slip(self) -> float:
        return 1.0 - self.f_r / self.f_sync

    @property
    def omega(self) -> float:
        return 2 * np.pi * self.f_r


def measure_frequencies(sig: dict) -> Frequencies:
    """f_s mesurée sur le courant, f_r sur la vibration (pas f_s = p·f_r).

    Un moteur asynchrone en charge glisse : la fréquence électrique est
    supérieure à p·f_r. On la mesure donc directement.
    """
    nominal_fr = OMEGA_SETPOINT / (2 * np.pi)
    f_s = peak_frequency(sig["i"], 0.8 * POLE_PAIRS * nominal_fr,
                         1.25 * POLE_PAIRS * nominal_fr)
    f_r = peak_frequency(sig["v"], 0.9 * nominal_fr, min(1.1 * nominal_fr,
                                                          f_s / POLE_PAIRS))
    return Frequencies(f_s=f_s, f_r=f_r)


# --------------------------------------------------------------------------
# Grandeurs dérivées du courant
# --------------------------------------------------------------------------
def current_squared(i: np.ndarray) -> np.ndarray:
    """(i - <i>)² centré.

    Le courant est d'abord centré : un offset de capteur I0 créerait sinon un
    terme parasite 2·I0·i(t) à la fréquence f_s dans i².
    """
    ic = i - np.mean(i)
    x = ic ** 2
    return x - np.mean(x)


def hilbert_envelope_squared(i: np.ndarray, trim: int = 0) -> np.ndarray:
    """|i_a(t)|² centré, avec i_a = i + j·H[i] le signal analytique.

    Pour un courant purement sinusoïdal, |i_a|² est constant : il ne contient
    donc pas la raie 2 f_s contrairement à i². ``trim`` échantillons sont mis
    à la moyenne aux deux bords (effets de bord de la TFD).
    """
    ic = i - np.mean(i)
    env2 = np.abs(signal.hilbert(ic)) ** 2
    if trim:
        core = env2[trim:-trim]
        env2 = env2.copy()
        env2[:trim] = np.mean(core)
        env2[-trim:] = np.mean(core)
    return env2 - np.mean(env2)


# --------------------------------------------------------------------------
# Filtrage optimal (Wiener RIF causal) — portage Python de rdbstc.m
# --------------------------------------------------------------------------
def _xcorr_biased(a: np.ndarray, b: np.ndarray, maxlag: int) -> np.ndarray:
    """R_ab[k] = (1/N) Σ_n a[n+k]·b[n], k = 0..maxlag-1 (calcul par FFT)."""
    n = len(a)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    fa = np.fft.rfft(a, nfft)
    fb = np.fft.rfft(b, nfft)
    return np.fft.irfft(fa * np.conj(fb), nfft)[:maxlag] / n


def wiener_fir(ref: np.ndarray, obs: np.ndarray, taps: int = WIENER_TAPS) -> np.ndarray:
    """Coefficients du filtre de Wiener RIF causal ref -> obs.

    Résout les équations normales de Wiener-Hopf R_rr w = r_or (matrice de
    Toeplitz d'autocorrélation biaisée), exactement comme rdbstc.m fourni
    avec le sujet.
    """
    r = ref - np.mean(ref)
    o = obs - np.mean(obs)
    r_rr = _xcorr_biased(r, r, taps)
    r_or = _xcorr_biased(o, r, taps)
    return solve_toeplitz(r_rr, r_or)


@dataclass
class WienerResult:
    estimate: np.ndarray    # partie de obs prédite à partir de ref
    residual: np.ndarray    # obs - estimate
    taps: np.ndarray        # coefficients du filtre (appris sur la 1re moitié)
    explained_train: float  # 1 - E[res²]/E[obs²] sur la moitié d'apprentissage
    explained_test: float   # idem sur la moitié de test (non vue)


def explained_fraction(obs: np.ndarray, residual: np.ndarray) -> float:
    """Part de puissance expliquée : 1 - E[res²] / E[obs²]."""
    o = obs - np.mean(obs)
    return float(1.0 - np.sum(residual ** 2) / np.sum(o ** 2))


def wiener_decompose(ref: np.ndarray, obs: np.ndarray,
                     taps: int = WIENER_TAPS) -> WienerResult:
    """Décompose obs = estimée (prédictible depuis ref) + résidu.

    Le filtre est appris sur la première moitié de l'enregistrement puis
    appliqué à tout le signal ; la part expliquée est évaluée séparément sur
    la seconde moitié (validation croisée), en ignorant le transitoire.
    """
    n = len(obs)
    half = n // 2
    w = wiener_fir(ref[:half], obs[:half], taps)
    r = ref - np.mean(ref[:half])
    o = obs - np.mean(obs[:half])
    est = signal.lfilter(w, 1.0, r)
    res = o - est
    train = slice(taps, half)
    test = slice(half + taps, n)
    return WienerResult(
        estimate=est,
        residual=res,
        taps=w,
        explained_train=explained_fraction(o[train], res[train]),
        explained_test=explained_fraction(o[test], res[test]),
    )


def coherence_bound(ref: np.ndarray, obs: np.ndarray) -> float:
    """Borne linéaire : ∫ γ²(f) S_oo(f) df / ∫ S_oo(f) df.

    Part maximale de la puissance de obs qu'un filtre linéaire (même non
    causal, de longueur infinie) peut prédire à partir de ref.
    """
    f, c = coherence(ref, obs)
    _, p = psd(obs)
    return float(np.sum(c * p) / np.sum(p))


# --------------------------------------------------------------------------
# Indicateurs
# --------------------------------------------------------------------------
def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - np.mean(x)) ** 2)))


def a_weighting_db(f: np.ndarray) -> np.ndarray:
    """Pondération A (CEI 61672) en dB."""
    f2 = np.asarray(f, dtype=float) ** 2
    num = 12194.0 ** 2 * f2 ** 2
    den = ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
           * (f2 + 12194.0 ** 2))
    with np.errstate(divide="ignore"):
        return 20 * np.log10(num / den) + 2.0


def sound_levels(s: np.ndarray, p_ref: float = 20e-6) -> tuple[float, float]:
    """Niveaux de pression acoustique (dB SPL, dB(A)), s supposé en Pa."""
    f, p = psd(s)
    df = f[1] - f[0]
    lin = 10 * np.log10(np.sum(p) * df / p_ref ** 2)
    wa = 10 ** (a_weighting_db(f[1:]) / 10)
    aw = 10 * np.log10(np.sum(p[1:] * wa) * df / p_ref ** 2)
    return float(lin), float(aw)


def ripple_statistics(i: np.ndarray, f_cut: float = 300.0) -> dict:
    """Ondulation de courant (composantes > f_cut) et fréquence moyenne.

    La fréquence moyenne est estimée par le nombre de passages par zéro de
    l'ondulation (un cycle = deux passages).
    """
    b, a = signal.butter(4, f_cut / (FS / 2), btype="high")
    r = signal.filtfilt(b, a, i - np.mean(i))
    crossings = np.count_nonzero(np.diff(np.signbit(r)))
    return {
        "ripple_rms_A": rms(r),
        "ripple_p2p_A": float(np.percentile(r, 99.5) - np.percentile(r, 0.5)),
        "mean_ripple_frequency_Hz": crossings / 2 / (len(r) / FS),
    }


def fundamental_rms(i: np.ndarray, f_s: float, half_width: float = 3.0) -> float:
    """Valeur efficace du fondamental du courant (bande f_s ± half_width)."""
    f, p = psd(i, nperseg=32_768)
    return float(np.sqrt(band_power(f, p, f_s - half_width, f_s + half_width)))
