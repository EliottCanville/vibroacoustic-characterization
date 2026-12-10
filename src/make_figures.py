#!/usr/bin/env python3
"""Génère toutes les figures (FR et EN) et le fichier de résultats chiffrés.

Usage (depuis la racine du dépôt) :

    python src/make_figures.py            # figures/fr, figures/en, results/results.json
    python src/make_figures.py --lang fr  # une seule langue

Les figures françaises illustrent le rapport, les anglaises la présentation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import vibroacoustics as va

ROOT = Path(__file__).resolve().parent.parent

# Couleurs (palette validée pour la vision des couleurs déficiente)
C_PWM = "#257de0"     # bleu  : MLI
C_HYST = "#f47230"    # orange : hystérésis
C_MEAS = "#a6a6a6"    # gris   : signal mesuré
C_EM = "#00b894"      # aqua   : part électromagnétique estimée
C_RES = "#191919"     # encre  : résidu
C_INK = "#191919"
C_MARK = "#666666"    # repères de fréquences
COLORS = {"pwm": C_PWM, "hyst": C_HYST}
QUANTITY = {"i": "current", "v": "vibration", "s": "sound"}

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "figure.dpi": 100,
    "savefig.dpi": 150,
})

# --------------------------------------------------------------------------
# Libellés
# --------------------------------------------------------------------------
TXT = {
    "fr": {
        "pwm": "MLI", "hyst": "Hystérésis",
        "time_s": "Temps [s]", "time_ms": "Temps [ms]", "freq": "Fréquence [Hz]",
        "i": "Courant [A]", "v": "Vibration [m/s²]", "s": "Son [Pa]",
        "psd_i": "DSP courant\n[dB re 1 A²/Hz]",
        "psd_v": "DSP vibration\n[dB re 1 (m/s²)²/Hz]",
        "psd_s": "DSP son\n[dB re 1 Pa²/Hz]",
        "psd_i2": "DSP de i²\n[dB re 1 A⁴/Hz]",
        "psd": "DSP [dB]",
        "current": "Courant", "vibration": "Vibration", "sound": "Son",
        "signals_title": "Signaux mesurés – {st}",
        "cmp_current": "Courant statorique sur une période électrique",
        "fundamental": "fondamental (filtré < 100 Hz)",
        "ripple": "ondulation {rms} A eff., ≈ {f} Hz en moyenne",
        "full_title": "Spectres – MLI (0–12,8 kHz)",
        "lf_title": "Spectres basses fréquences – MLI",
        "zoom_title": "Autour de la fréquence de découpage – MLI",
        "cmp_title": "{q} – MLI vs hystérésis",
        "global": "0–12,8 kHz", "lf": "0–500 Hz", "mf": "500–3000 Hz", "hf": "3–7 kHz",
        "i2v_title": "Spectres de i² et de la vibration – MLI",
        "coh": "Cohérence γ²", "coh_title": "Cohérence i² – vibration",
        "coh_i2": "γ²(i², v)", "coh_env": "γ²(|i$_a$|², v)",
        "hilb_title": "Enveloppe de Hilbert du courant – MLI",
        "env": "enveloppe |i$_a$(t)|",
        "i2_c": "i² centré", "env2_c": "|i$_a$|² centré", "a2": "[A²]",
        "hilb_cmp_title": "Référence i² ou enveloppe² de Hilbert ?",
        "around5k": "4–6 kHz",
        "w_title": "Filtre de Wiener RIF causal i² → vibration ({taps} coefficients)",
        "w_gain": "|W(f)| [dB]", "w_note": "gain significatif seulement où γ² est élevée",
        "measured": "mesuré", "em": "estimé depuis i² (électromagnétique)",
        "residual": "résidu (autres sources)",
        "dec_v_title": "Décomposition de la vibration",
        "dec_s_title": "Décomposition du son",
        "explained": "part expliquée {x:.0f} %",
        "syn_title": "Synthèse – MLI vs hystérésis",
        "expl_bar": "Part expliquée par i²\n(Wiener, données de test) [%]",
        "spl_bar": "Niveau sonore [dB(A)]",
        "vib_short": "vibration", "sound_short": "son",
        "dec": ",", "slip": "glissement",
        "ripple_pwm": "ondulation {rms} A eff., découpage $f_c$ = {f} Hz",
    },
    "en": {
        "pwm": "PWM", "hyst": "Hysteresis",
        "time_s": "Time [s]", "time_ms": "Time [ms]", "freq": "Frequency [Hz]",
        "i": "Current [A]", "v": "Vibration [m/s²]", "s": "Sound [Pa]",
        "psd_i": "Current PSD\n[dB re 1 A²/Hz]",
        "psd_v": "Vibration PSD\n[dB re 1 (m/s²)²/Hz]",
        "psd_s": "Sound PSD\n[dB re 1 Pa²/Hz]",
        "psd_i2": "i² PSD\n[dB re 1 A⁴/Hz]",
        "psd": "PSD [dB]",
        "current": "Current", "vibration": "Vibration", "sound": "Sound",
        "signals_title": "Measured signals – {st}",
        "cmp_current": "Stator current over one electrical period",
        "fundamental": "fundamental (low-pass < 100 Hz)",
        "ripple": "ripple {rms} A rms, ≈ {f} Hz on average",
        "full_title": "Spectra – PWM (0–12.8 kHz)",
        "lf_title": "Low-frequency spectra – PWM",
        "zoom_title": "Around the switching frequency – PWM",
        "cmp_title": "{q} – PWM vs hysteresis",
        "global": "0–12.8 kHz", "lf": "0–500 Hz", "mf": "500–3000 Hz", "hf": "3–7 kHz",
        "i2v_title": "Spectra of i² and of the vibration – PWM",
        "coh": "Coherence γ²", "coh_title": "Coherence i² – vibration",
        "coh_i2": "γ²(i², v)", "coh_env": "γ²(|i$_a$|², v)",
        "hilb_title": "Hilbert envelope of the current – PWM",
        "env": "envelope |i$_a$(t)|",
        "i2_c": "centred i²", "env2_c": "centred |i$_a$|²", "a2": "[A²]",
        "hilb_cmp_title": "Reference: i² or squared Hilbert envelope?",
        "around5k": "4–6 kHz",
        "w_title": "Causal FIR Wiener filter i² → vibration ({taps} taps)",
        "w_gain": "|W(f)| [dB]", "w_note": "gain is meaningful only where γ² is high",
        "measured": "measured", "em": "estimated from i² (electromagnetic)",
        "residual": "residual (other sources)",
        "dec_v_title": "Vibration decomposition",
        "dec_s_title": "Sound decomposition",
        "explained": "explained share {x:.0f} %",
        "syn_title": "Synthesis – PWM vs hysteresis",
        "expl_bar": "Share explained by i²\n(Wiener, test data) [%]",
        "spl_bar": "Sound level [dB(A)]",
        "vib_short": "vibration", "sound_short": "sound",
        "dec": ".", "slip": "slip",
        "ripple_pwm": "ripple {rms} A rms, switching $f_c$ = {f} Hz",
    },
}


def num(x, nd, T):
    """Nombre formaté avec le séparateur décimal de la langue."""
    return f"{x:.{nd}f}".replace(".", T["dec"])


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-20))


def vline(ax, f, label=None, style="--", color=C_MARK, alpha=0.8, text_y=None):
    ax.axvline(f, color=color, linestyle=style, linewidth=0.9, alpha=alpha)
    if label and text_y is not None:
        ax.text(f, text_y, label, rotation=90, va="top", ha="right",
                fontsize=11, color=C_MARK,
                transform=ax.get_xaxis_transform())


def save(fig, out_dir: Path | None, rel: str):
    """Enregistre la figure ; avec out_dir=None (notebook), la laisse affichée."""
    if out_dir is None:
        return
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Calculs
# --------------------------------------------------------------------------
def compute(data: dict) -> dict:
    """Tous les calculs : spectres, cohérences, filtres de Wiener, indicateurs."""
    res = {}
    for st, sig in data.items():
        i, v, s = sig["i"], sig["v"], sig["s"]
        fr = va.measure_frequencies(sig)
        i2 = va.current_squared(i)
        env2 = va.hilbert_envelope_squared(i, trim=2048)

        # fréquence porteuse MLI : milieu des raies f_c ± 2 f_s du courant
        if st == "pwm":
            lo = va.peak_frequency(i, va.F_PWM - 2 * fr.f_s - 10, va.F_PWM - 2 * fr.f_s + 10)
            hi = va.peak_frequency(i, va.F_PWM + 2 * fr.f_s - 10, va.F_PWM + 2 * fr.f_s + 10)
            f_c = 0.5 * (lo + hi)
        else:
            f_c = None

        spec = {k: va.psd(x) for k, x in (("i", i), ("v", v), ("s", s), ("i2", i2))}
        f = spec["i"][0]
        coh_i2_v = va.coherence(i2, v)[1]
        coh_env_v = va.coherence(env2, v)[1]
        coh_i_v = va.coherence(i, v)[1]
        coh_i2_s = va.coherence(i2, s)[1]

        w_v = va.wiener_decompose(i2, v)
        w_s = va.wiener_decompose(i2, s)
        w_v_env = va.wiener_decompose(env2, v)
        w_s_env = va.wiener_decompose(env2, s)
        w_v_i = va.wiener_decompose(i - np.mean(i), v)

        def coh_at(c, f0):
            k = int(np.argmin(np.abs(f - f0)))
            return float(np.max(c[max(k - 1, 0):k + 2]))

        lines = {"f_r": fr.f_r, "2f_s": 2 * fr.f_s, "4f_s": 4 * fr.f_s, "6f_s": 6 * fr.f_s}
        bands = [(0, 100), (100, 500), (500, 2000), (2000, 6000), (6000, va.FS / 2)]

        def band_share(key):
            ff, p = spec[key]
            tot = va.band_power(ff, p, 0, va.FS / 2 + 1)
            return {f"{a:.0f}-{b:.0f}": 100 * va.band_power(ff, p, a, b) / tot for a, b in bands}

        spl, spl_a = va.sound_levels(s)
        res[st] = {
            "freq": fr, "f_c": f_c, "i2": i2, "env2": env2, "spec": spec, "f": f,
            "coh_i2_v": coh_i2_v, "coh_env_v": coh_env_v, "coh_i_v": coh_i_v,
            "coh_i2_s": coh_i2_s,
            "w_v": w_v, "w_s": w_s,
            "summary": {
                "f_s_Hz": fr.f_s, "f_r_Hz": fr.f_r, "omega_rad_s": fr.omega,
                "slip_percent": 100 * fr.slip, "f_c_Hz": f_c,
                "rms": {"i_A": va.rms(i), "v_m_s2": va.rms(v), "s_Pa": va.rms(s)},
                "crest_factor_i": float(np.max(np.abs(i - np.mean(i))) / va.rms(i)),
                "current_offset_A": float(np.mean(i)),
                "fundamental_rms_A": va.fundamental_rms(i, fr.f_s),
                "ripple": va.ripple_statistics(i),
                "sound_level_dB_SPL": spl, "sound_level_dBA": spl_a,
                "band_power_percent": {k: band_share(k) for k in ("i", "v", "s")},
                "coherence_i2_v_at_lines": {k: coh_at(coh_i2_v, f0) for k, f0 in lines.items()},
                "coherence_i_v_at_lines": {k: coh_at(coh_i_v, f0) for k, f0 in lines.items()},
                "wiener_taps": va.WIENER_TAPS,
                "explained_percent": {
                    "vibration_from_i2": {"train": 100 * w_v.explained_train,
                                          "test": 100 * w_v.explained_test},
                    "sound_from_i2": {"train": 100 * w_s.explained_train,
                                      "test": 100 * w_s.explained_test},
                    "vibration_from_env2": {"train": 100 * w_v_env.explained_train,
                                            "test": 100 * w_v_env.explained_test},
                    "sound_from_env2": {"train": 100 * w_s_env.explained_train,
                                        "test": 100 * w_s_env.explained_test},
                    "vibration_from_i": {"train": 100 * w_v_i.explained_train,
                                         "test": 100 * w_v_i.explained_test},
                },
                "coherence_bound_percent": {
                    "vibration_from_i2": 100 * va.coherence_bound(i2, v),
                    "sound_from_i2": 100 * va.coherence_bound(i2, s),
                },
            },
        }
    return res


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_signals(data, res, st, T, out):
    sig, fr = data[st], res[st]["freq"]
    t = np.arange(len(sig["i"])) / va.FS
    m = t < 0.1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    for ax, k in zip(axes, "ivs"):
        ax.plot(t[m] * 1e3, sig[k][m], color=COLORS[st], linewidth=0.7)
        ax.set_title(T[QUANTITY[k]])
        ax.set_ylabel(T[k])
        ax.set_xlabel(T["time_ms"])
        ax.set_xlim(0, 100)
    fig.suptitle(T["signals_title"].format(st=T[st])
                 + f"  ($f_s$ = {num(fr.f_s, 2, T)} Hz)")
    save(fig, out, f"01_temporal_analysis/0{1 if st == 'pwm' else 2}_{st}_signals_time.png")


def fig_current_comparison(data, res, T, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True, sharey=True)
    b, a = signal.butter(4, 100 / (va.FS / 2))
    for ax, st in zip(axes, va.STRATEGIES):
        i = data[st]["i"] - np.mean(data[st]["i"])
        t = np.arange(len(i)) / va.FS
        period = 1 / res[st]["freq"].f_s
        m = (t >= 1.0) & (t < 1.0 + period)
        fund = signal.filtfilt(b, a, i)
        ax.plot((t[m] - 1.0) * 1e3, i[m], color=COLORS[st], linewidth=0.8, label=T[st])
        ax.plot((t[m] - 1.0) * 1e3, fund[m], color=C_INK, linestyle="--", linewidth=1.2,
                label=T["fundamental"])
        rip = res[st]["summary"]["ripple"]
        if st == "pwm":
            sub = T["ripple_pwm"].format(rms=num(rip["ripple_rms_A"], 1, T),
                                         f=num(res[st]["f_c"], 0, T))
        else:
            sub = T["ripple"].format(rms=num(rip["ripple_rms_A"], 1, T),
                                     f=num(rip["mean_ripple_frequency_Hz"], 0, T))
        ax.set_title(f"{T[st]} – {sub}", fontsize=13)
        ax.set_xlabel(T["time_ms"])
    axes[0].set_ylabel(T["i"])
    handles = [axes[0].lines[0], axes[1].lines[0], axes[0].lines[1]]
    fig.legend(handles, [T["pwm"], T["hyst"], T["fundamental"]], loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(T["cmp_current"])
    save(fig, out, "01_temporal_analysis/03_current_comparison_time.png")


def fig_pwm_full(res, T, out):
    r = res["pwm"]
    fc = r["f_c"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    for ax, k in zip(axes, "ivs"):
        f, p = r["spec"][k]
        ax.plot(f, db(p), color=C_PWM, linewidth=0.6)
        for mult in (1, 2):
            ax.axvline(mult * fc, color=C_MARK, linestyle="--", linewidth=0.8)
        ax.set_xlim(0, va.FS / 2)
        ax.set_xticks([0, 2500, 5000, 7500, 10000, 12500])
        ax.set_xticklabels(["0", f"2{T['dec']}5k", "5k", f"7{T['dec']}5k", "10k",
                            f"12{T['dec']}5k"])
        ax.set_xlabel(T["freq"])
        ax.set_ylabel(T[f"psd_{k}"])
        ax.set_title(T[QUANTITY[k]])
    fig.suptitle(T["full_title"] + f"  –  $f_c$ = {num(fc, 0, T)} Hz (- -), 2$f_c$")
    save(fig, out, "02_spectral_analysis/01_pwm_spectra_full.png")


def fig_pwm_lowfreq(res, T, out):
    r = res["pwm"]
    fr = r["freq"]
    marks = [(fr.f_r, "$f_r$"), (fr.f_s, "$f_s$"), (2 * fr.f_s, "$2f_s$"),
             (4 * fr.f_s, "$4f_s$"), (6 * fr.f_s, "$6f_s$"), (8 * fr.f_s, "$8f_s$")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    for ax, k in zip(axes, "ivs"):
        f, p = r["spec"][k]
        ax.plot(f, db(p), color=C_PWM, linewidth=1.0)
        ax.set_xlim(0, 300)
        for f0, lab in marks:
            vline(ax, f0, lab, text_y=0.98)
        ax.set_xlabel(T["freq"])
        ax.set_ylabel(T[f"psd_{k}"])
        ax.set_title(T[QUANTITY[k]])
    fig.suptitle(T["lf_title"] + f"  –  $f_r$ = {num(fr.f_r, 2, T)} Hz, "
                 f"$f_s$ = {num(fr.f_s, 2, T)} Hz, {T['slip']} {num(100 * fr.slip, 1, T)} %")
    save(fig, out, "02_spectral_analysis/02_pwm_spectra_lowfreq.png")


def fig_pwm_zoom(res, T, out):
    r = res["pwm"]
    fs_ = r["freq"].f_s
    fc = r["f_c"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    for ax, k in zip(axes, "ivs"):
        f, p = r["spec"][k]
        ax.plot(f, db(p), color=C_PWM, linewidth=1.0)
        if k == "i":
            offs = [-4, -2, 2, 4]
        else:
            offs = [-5, -3, -1, 1, 3, 5]
        for n in offs:
            ax.axvline(fc + n * fs_, color=C_EM if k != "i" else C_MARK,
                       linestyle=":", linewidth=1.2)
        ax.axvline(fc, color=C_MARK, linestyle="--", linewidth=0.9)
        ax.set_xlim(fc - 300, fc + 300)
        ax.set_xlabel(T["freq"])
        ax.set_ylabel(T[f"psd_{k}"])
        ax.set_title(T[QUANTITY[k]])
    axes[0].set_title(f"{T['current']} : $f_c \\pm 2k\\,f_s$" if T["dec"] == "," else
                      f"{T['current']}: $f_c \\pm 2k\\,f_s$")
    for ax, q in zip(axes[1:], ("vibration", "sound")):
        sep = " : " if T["dec"] == "," else ": "
        ax.set_title(f"{T[q]}{sep}$f_c \\pm (2k+1)\\,f_s$")
    fig.suptitle(T["zoom_title"] + f"  ($f_c$ = {num(fc, 0, T)} Hz, "
                 f"$f_s$ = {num(fs_, 1, T)} Hz)")
    save(fig, out, "02_spectral_analysis/03_pwm_zoom_5kHz.png")


def fig_strategy_comparison(res, T, out):
    ranges = [("global", 0, va.FS / 2), ("lf", 0, 500), ("mf", 500, 3000), ("hf", 3000, 7000)]
    for idx, (k, q) in enumerate((("i", "current"), ("v", "vibration"), ("s", "sound")), 1):
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), constrained_layout=True)
        for ax, (rk, a, b) in zip(axes.ravel(), ranges):
            for st in va.STRATEGIES:
                f, p = res[st]["spec"][k]
                ax.plot(f, db(p), color=COLORS[st], linewidth=0.8, label=T[st],
                        alpha=0.9 if st == "pwm" else 0.85)
            ax.set_xlim(a, b)
            ax.set_title(T[rk], fontsize=13)
        for ax in axes[1]:
            ax.set_xlabel(T["freq"])
        for ax in axes[:, 0]:
            ax.set_ylabel(T["psd"])
        axes[0, 0].legend(loc="upper right")
        fig.suptitle(T["cmp_title"].format(q=T[q]))
        save(fig, out, f"03_strategy_comparison/0{idx}_{QUANTITY[k]}_spectra_comparison.png")


def fig_i2_vs_v(res, T, out):
    r = res["pwm"]
    fr = r["freq"]
    marks = [(fr.f_r, "$f_r$"), (2 * fr.f_s, "$2f_s$"), (4 * fr.f_s, "$4f_s$"),
             (6 * fr.f_s, "$6f_s$")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    for ax, k in zip(axes, ("i2", "v")):
        f, p = r["spec"][k]
        ax.plot(f, db(p), color=C_PWM, linewidth=1.0)
        ax.set_xlim(0, 300)
        for f0, lab in marks:
            vline(ax, f0, lab, text_y=0.98)
        ax.set_xlabel(T["freq"])
        ax.set_ylabel(T["psd_i2"] if k == "i2" else T["psd_v"])
        ax.set_title("i²" if k == "i2" else T["vibration"])
    fig.suptitle(T["i2v_title"])
    save(fig, out, "04_current_vibration_correlation/01_i2_vs_vibration_spectra_pwm.png")


def fig_coherence(res, T, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), constrained_layout=True)
    for row, st in enumerate(va.STRATEGIES):
        r = res[st]
        fr = r["freq"]
        for col, (a, b) in enumerate(((0, va.FS / 2), (0, 500))):
            ax = axes[row, col]
            ax.plot(r["f"], r["coh_i2_v"], color=COLORS[st], linewidth=0.8)
            ax.set_xlim(a, b)
            ax.set_ylim(0, 1.02)
            if col == 1:
                for f0, lab in ((fr.f_r, "$f_r$"), (2 * fr.f_s, "$2f_s$"),
                                (4 * fr.f_s, "$4f_s$"), (6 * fr.f_s, "$6f_s$")):
                    vline(ax, f0, lab, text_y=0.98)
            ax.set_title(f"{T[st]} – {T['global'] if col == 0 else T['lf']}", fontsize=13)
            if col == 0:
                ax.set_ylabel(T["coh"])
            if row == 1:
                ax.set_xlabel(T["freq"])
    fig.suptitle(T["coh_title"])
    save(fig, out, "05_coherence_analysis/01_coherence_i2_vibration.png")


def fig_hilbert_time(data, res, T, out):
    i = data["pwm"]["i"] - np.mean(data["pwm"]["i"])
    t = np.arange(len(i)) / va.FS
    env = np.abs(signal.hilbert(i))
    period = 1 / res["pwm"]["freq"].f_s
    m = (t >= 1.0) & (t < 1.0 + 2 * period)
    tm = (t[m] - 1.0) * 1e3
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    axes[0].plot(tm, i[m], color=C_PWM, linewidth=0.7, label="i(t)")
    axes[0].plot(tm, env[m], color=C_INK, linewidth=1.2, label=T["env"])
    axes[0].set_ylabel(T["i"])
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    axes[1].plot(tm, res["pwm"]["i2"][m], color=C_PWM, linewidth=0.8, label=T["i2_c"])
    axes[1].plot(tm, res["pwm"]["env2"][m], color=C_INK, linewidth=1.0, label=T["env2_c"])
    axes[1].set_ylabel(T["a2"])
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    for ax in axes:
        ax.set_xlabel(T["time_ms"])
    fig.suptitle(T["hilb_title"])
    save(fig, out, "05_coherence_analysis/02_hilbert_envelope_time.png")


def fig_hilbert_coherence(res, T, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), constrained_layout=True)
    for row, st in enumerate(va.STRATEGIES):
        r = res[st]
        for col, (a, b) in enumerate(((0, 500), (4000, 6000))):
            ax = axes[row, col]
            ax.plot(r["f"], r["coh_i2_v"], color=COLORS[st], linewidth=1.0, label=T["coh_i2"])
            ax.plot(r["f"], r["coh_env_v"], color=C_INK, linewidth=0.9, linestyle="--",
                    label=T["coh_env"])
            ax.set_xlim(a, b)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{T[st]} – {T['lf'] if col == 0 else T['around5k']}", fontsize=13)
            if col == 0:
                ax.set_ylabel(T["coh"])
            if row == 1:
                ax.set_xlabel(T["freq"])
        axes[row, 0].legend(loc="upper right")
    fig.suptitle(T["hilb_cmp_title"])
    save(fig, out, "05_coherence_analysis/03_coherence_hilbert_comparison.png")


def fig_wiener_filter(res, T, out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), constrained_layout=True, sharex=True)
    for st in va.STRATEGIES:
        w = res[st]["w_v"].taps
        f, h = signal.freqz(w, 1, worN=8192, fs=va.FS)
        axes[0].plot(f, 20 * np.log10(np.abs(h) + 1e-12), color=COLORS[st], linewidth=0.8,
                     label=T[st])
        axes[1].plot(res[st]["f"], res[st]["coh_i2_v"], color=COLORS[st], linewidth=0.8,
                     label=T[st])
    axes[0].set_ylabel(T["w_gain"])
    axes[0].legend(loc="upper right")
    axes[0].text(0.01, 0.04, T["w_note"], transform=axes[0].transAxes, fontsize=12)
    axes[1].set_ylabel(T["coh"])
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel(T["freq"])
    axes[1].set_xlim(0, va.FS / 2)
    fig.suptitle(T["w_title"].format(taps=va.WIENER_TAPS))
    save(fig, out, "06_wiener_filtering/01_transfer_function_wiener.png")


def _decomposition(data, res, T, out, key, rel, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), constrained_layout=True)
    for row, st in enumerate(va.STRATEGIES):
        w = res[st]["w_v" if key == "v" else "w_s"]
        half = len(w.estimate) // 2
        sl = slice(half, None)  # spectres calculés sur la moitié de test
        f, p_m = va.psd(data[st][key][sl])
        _, p_e = va.psd(w.estimate[sl])
        _, p_r = va.psd(w.residual[sl])
        for col, (a, b) in enumerate(((0, 300), (0, va.FS / 2))):
            ax = axes[row, col]
            ax.plot(f, db(p_m), color=C_MEAS, linewidth=2.0, label=T["measured"])
            ax.plot(f, db(p_e), color=C_EM, linewidth=1.0, label=T["em"])
            ax.plot(f, db(p_r), color=C_RES, linewidth=0.7, label=T["residual"])
            ax.set_xlim(a, b)
            ax.set_title(f"{T[st]} – {T['explained'].format(x=100 * w.explained_test)}"
                         f" ({'0–300 Hz' if col == 0 else T['global']})",
                         fontsize=13)
            if col == 0:
                ax.set_ylabel(T["psd"])
            if row == 1:
                ax.set_xlabel(T["freq"])
    fig.legend(axes[0, 0].lines, [T["measured"], T["em"], T["residual"]],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title)
    save(fig, out, rel)


def fig_synthesis(data, res, T, out):
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    ax = fig.add_subplot(gs[0, :])
    for st in va.STRATEGIES:
        i = data[st]["i"] - np.mean(data[st]["i"])
        t = np.arange(len(i)) / va.FS
        m = (t >= 1.0) & (t < 1.05)
        ax.plot((t[m] - 1.0) * 1e3, i[m], color=COLORS[st], linewidth=0.9, label=T[st])
    ax.set_xlabel(T["time_ms"])
    ax.set_ylabel(T["i"])
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    for col, (k, q) in enumerate((("i", "current"), ("v", "vibration"), ("s", "sound"))):
        ax = fig.add_subplot(gs[1, col])
        for st in va.STRATEGIES:
            f, p = res[st]["spec"][k]
            ax.plot(f, db(p), color=COLORS[st], linewidth=0.6, label=T[st])
        ax.set_xlim(0, 7000)
        ax.set_title(T[q], fontsize=13)
        ax.set_xlabel(T["freq"])
        ax.set_ylabel(T["psd"])
    ax = fig.add_subplot(gs[2, 0])
    for st in va.STRATEGIES:
        ax.plot(res[st]["f"], res[st]["coh_i2_v"], color=COLORS[st], linewidth=0.6, label=T[st])
    ax.set_xlim(0, 7000)
    ax.set_ylim(0, 1.02)
    ax.set_title(T["coh_title"], fontsize=13)
    ax.set_xlabel(T["freq"])
    ax.set_ylabel(T["coh"])

    ax = fig.add_subplot(gs[2, 1])
    groups = [T["vib_short"], T["sound_short"]]
    x = np.arange(len(groups))
    width = 0.36
    for j, st in enumerate(va.STRATEGIES):
        e = res[st]["summary"]["explained_percent"]
        vals = [e["vibration_from_i2"]["test"], e["sound_from_i2"]["test"]]
        bars = ax.bar(x + (j - 0.5) * (width + 0.02), vals, width, color=COLORS[st],
                      label=T[st], edgecolor="white", linewidth=2)
        for b_, val in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 2, f"{val:.0f} %",
                    ha="center", va="bottom", fontsize=12, color=C_INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 110)
    ax.set_ylabel(T["expl_bar"], fontsize=12)
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[2, 2])
    vals = [res[st]["summary"]["sound_level_dBA"] for st in va.STRATEGIES]
    bars = ax.bar([T[st] for st in va.STRATEGIES], vals,
                  color=[COLORS[st] for st in va.STRATEGIES], width=0.55,
                  edgecolor="white", linewidth=2)
    for b_, val in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 1.5, num(val, 1, T),
                ha="center", va="bottom", fontsize=12, color=C_INK)
    ax.set_ylim(0, 80)
    ax.set_ylabel(T["spl_bar"], fontsize=12)
    ax.grid(axis="x", visible=False)
    fig.suptitle(T["syn_title"], fontsize=17)
    save(fig, out, "07_synthesis/01_final_synthesis.png")


def make_all(data, res, lang: str):
    T = TXT[lang]
    out = ROOT / "figures" / lang
    fig_signals(data, res, "pwm", T, out)
    fig_signals(data, res, "hyst", T, out)
    fig_current_comparison(data, res, T, out)
    fig_pwm_full(res, T, out)
    fig_pwm_lowfreq(res, T, out)
    fig_pwm_zoom(res, T, out)
    fig_strategy_comparison(res, T, out)
    fig_i2_vs_v(res, T, out)
    fig_coherence(res, T, out)
    fig_hilbert_time(data, res, T, out)
    fig_hilbert_coherence(res, T, out)
    fig_wiener_filter(res, T, out)
    _decomposition(data, res, T, out, "v", "06_wiener_filtering/02_vibration_decomposition.png",
                   T["dec_v_title"])
    _decomposition(data, res, T, out, "s", "06_wiener_filtering/03_sound_decomposition.png",
                   T["dec_s_title"])
    fig_synthesis(data, res, T, out)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("fr", "en", "all"), default="all")
    args = parser.parse_args()
    plt.switch_backend("Agg")

    data = va.load_all()
    res = compute(data)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    summary = {st: res[st]["summary"] for st in va.STRATEGIES}
    (results_dir / "results.json").write_text(
        json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    for lang in (("fr", "en") if args.lang == "all" else (args.lang,)):
        make_all(data, res, lang)
        print(f"figures/{lang} : OK")

    for st in va.STRATEGIES:
        s = summary[st]
        e = s["explained_percent"]
        print(f"[{st}] f_s = {s['f_s_Hz']:.2f} Hz, f_r = {s['f_r_Hz']:.2f} Hz, "
              f"glissement = {s['slip_percent']:.1f} %, "
              f"vibration expliquée par i² = {e['vibration_from_i2']['test']:.1f} %, "
              f"son = {e['sound_from_i2']['test']:.1f} %, "
              f"{s['sound_level_dBA']:.1f} dB(A)")
    print("Résultats : results/results.json")


if __name__ == "__main__":
    main()
