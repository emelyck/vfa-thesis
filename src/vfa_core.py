"""Contour detection engine. Internals use Spanish identifiers (the code was
written during the experimental work); the public entry points used by the
figure scripts are Video(path) and extraer_contornos(video, start, end, cfg),
which returns the radii in pixels and the centre of each frame.
"""

"""
vfa_nucleo.py — Motor del análisis de fluctuaciones de vesículas (VFA)
=====================================================================

Este archivo contiene toda la física y el procesamiento de imágenes.
NO se ejecuta solo: lo llama `correr_vfa.py`, que es el que tú abres y editas.

Guárdalo en la misma carpeta que `correr_vfa.py` y no lo modifiques.

Etapas, en orden:
  1. Lee el video imagen por imagen (nunca carga el video completo en memoria).
  2. Encuentra el centro y el contorno aproximado de la vesícula.
  3. Detecta el contorno de cada imagen con precisión subpíxel (correlación con
     una plantilla del perfil radial del borde).
  4. Calcula Ξ(γ,t) por correlación circular (FFT) y los modos de Legendre ξ_l(t).
  5. Estima κ y Σ̃ ajustando ⟨ξ_l⟩ al modelo de equipartición (χ² ponderado).
  6. Verificación independiente: tiempos de relajación τ_l → κ dinámico
     (Milner–Safran).
  7. Control de calidad: N_ef, piso de ruido, deriva del radio, forma estática.

Autor del análisis: Dynna Rangel Peñafiel
Referencia: Ipsen, Hansen y Bhatia, "Vesicle fluctuation analysis",
            en The Giant Vesicle Book (Dimova y Marques, eds.), cap. 14.
"""

import os
import numpy as np
from numpy.polynomial import legendre as Lg
from scipy import ndimage, optimize
from PIL import Image

_trapz = getattr(np, "trapezoid", None) or np.trapz


# =============================================================================
# 1. LECTURA DEL VIDEO  (sin cargarlo entero en memoria)
# =============================================================================

class Video:
    """TIFF de varias páginas o .npy (imágenes, alto, ancho), leído imagen por imagen.

    La memoria que usa no depende del número de imágenes: por eso se pueden
    analizar videos completos de 10 000 fotogramas en un portátil.
    """

    def __init__(self, ruta):
        self.ruta = ruta
        self.nombre = os.path.splitext(os.path.basename(ruta))[0]
        if ruta.lower().endswith(".npy"):
            self._datos = np.load(ruta, mmap_mode="r")
            self.n = self._datos.shape[0]
            self.alto, self.ancho = self._datos.shape[1:3]
            self._im = None
        else:
            self._im = Image.open(ruta)
            self.n = getattr(self._im, "n_frames", 1)
            self.ancho, self.alto = self._im.size
            self._datos = None

    def __getitem__(self, i):
        if self._im is None:
            return np.asarray(self._datos[i], dtype=float)
        self._im.seek(int(i))
        return np.array(self._im, dtype=float)

    def __len__(self):
        return self.n

    def promedio(self, indices):
        """Imagen promedio de una lista de índices (para centro y plantilla)."""
        acc = None
        for i in indices:
            im = self[i]
            acc = im if acc is None else acc + im
        return acc / len(indices)


# =============================================================================
# 2. GEOMETRÍA: CENTRO Y CONTORNO APROXIMADO
# =============================================================================

def _perfiles(img, cx, cy, phis, rr):
    """Intensidad a lo largo de rayos que salen de (cx, cy). Matriz (n_ang, n_r)."""
    X = cx + np.outer(np.cos(phis), rr)
    Y = cy + np.outer(np.sin(phis), rr)
    return ndimage.map_coordinates(img, [Y, X], order=1, mode="nearest")


def _ajustar_circulo(R, phis, cx, cy):
    """Círculo de mínimos cuadrados que pasa por los puntos del contorno."""
    ok = np.isfinite(R)
    X = cx + R[ok] * np.cos(phis[ok])
    Y = cy + R[ok] * np.sin(phis[ok])
    A = np.c_[2 * X, 2 * Y, np.ones(ok.sum())]
    sol = np.linalg.lstsq(A, X ** 2 + Y ** 2, rcond=None)[0]
    return sol[0], sol[1], np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)


def estimar_centro_y_radio(media):
    """Centro y radio aproximados de la vesícula más grande de la imagen promedio.

    Se queda con el objeto de borde más extenso, así que no la confunden las
    partículas ni las vesículas pequeñas que haya en el campo.
    """
    s = ndimage.gaussian_filter(media, 3)
    g = np.hypot(ndimage.sobel(s, 0), ndimage.sobel(s, 1))
    lab, _ = ndimage.label(g > np.percentile(g, 97))
    mejor, ext_max = 1, -1
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ext = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        if ext > ext_max:
            mejor, ext_max = i, ext
    ys, xs = np.nonzero(lab == mejor)
    A = np.c_[2 * xs, 2 * ys, np.ones(len(xs))]
    sol = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)[0]
    cx, cy = sol[0], sol[1]
    return cx, cy, np.sqrt(sol[2] + cx ** 2 + cy ** 2)


def contorno_inicial(media, cx, cy, rb, n_ang, borde="oscuro", ventana=30.0):
    """Contorno aproximado sobre la imagen promedio.

    En cada rayo toma el mínimo de intensidad (borde='oscuro', contraste de fases)
    o el máximo ('brillante', fluorescencia). Itera recentrando para que funcione
    también con vesículas que no son círculos perfectos.
    """
    phis = np.arange(n_ang) * 2 * np.pi / n_ang
    s = ndimage.gaussian_filter(media, 1.5)
    for _ in range(3):
        rr = np.arange(max(3, rb - ventana), rb + ventana, 0.25)
        P = _perfiles(s, cx, cy, phis, rr)
        R = rr[np.argmin(P, 1)] if borde == "oscuro" else rr[np.argmax(P, 1)]
        R = ndimage.median_filter(R, size=9, mode="wrap")
        cx, cy, rb = _ajustar_circulo(R, phis, cx, cy)
        ventana = 20.0
    rr = np.arange(max(3, rb - ventana), rb + ventana, 0.25)
    P = _perfiles(s, cx, cy, phis, rr)
    R = rr[np.argmin(P, 1)] if borde == "oscuro" else rr[np.argmax(P, 1)]
    R = ndimage.median_filter(R, size=9, mode="wrap")
    return cx, cy, R


# =============================================================================
# 3. DETECCIÓN SUBPÍXEL DEL CONTORNO
# =============================================================================

class DetectorContorno:
    """Borde con precisión subpíxel por correlación con una plantilla radial.

    En cada dirección se extrae el perfil de intensidad alrededor del borde de la
    imagen anterior y se correlaciona con una plantilla construida a partir de la
    imagen promedio. El máximo de la correlación, interpolado con una parábola, da
    la posición del borde con resolución mucho mejor que un píxel.

    El centro se recalcula en cada imagen, así que el modo l = 1 (traslación) se
    suprime solo y no contamina los modos físicos.
    """

    def __init__(self, media, cx, cy, rref, suavizado=1.0,
                 semi=10.0, paso=0.05, rango=3.0):
        n_ang = len(rref)
        self.phis = np.arange(n_ang) * 2 * np.pi / n_ang
        self.paso = paso
        self.suavizado = suavizado
        self.dr = np.arange(-semi, semi + 1e-9, paso)
        self.dr_big = np.arange(-semi - rango - 1, semi + rango + 1 + 1e-9, paso)
        s = ndimage.gaussian_filter(media, suavizado)
        rad = rref[:, None] + self.dr[None, :]
        X = cx + np.cos(self.phis)[:, None] * rad
        Y = cy + np.sin(self.phis)[:, None] * rad
        t = ndimage.map_coordinates(s, [Y, X], order=1, mode="nearest").mean(0)
        self.tmpl = (t - t.mean()) / t.std()
        self.desp = np.arange(-rango, rango + 1e-9, paso)
        self.offs = np.round(
            (self.desp - (self.dr_big[0] - self.dr[0])) / paso).astype(int)
        self.cx, self.cy = cx, cy
        self.rref = rref.astype(float).copy()

    def _buscar(self, s):
        n = len(self.dr)
        idx = np.arange(len(self.phis))
        rad = self.rref[:, None] + self.dr_big[None, :]
        X = self.cx + np.cos(self.phis)[:, None] * rad
        Y = self.cy + np.sin(self.phis)[:, None] * rad
        P = ndimage.map_coordinates(s, [Y, X], order=1, mode="nearest")
        P = P - P.mean(1, keepdims=True)
        cc = np.stack([(P[:, o:o + n] * self.tmpl).sum(1) for o in self.offs], 1)
        k = np.clip(np.argmax(cc, 1), 1, len(self.desp) - 2)
        y0, y1, y2 = cc[idx, k - 1], cc[idx, k], cc[idx, k + 1]
        den = y0 - 2 * y1 + y2
        d = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, 1), 0.0)
        R = self.rref + self.desp[k] + d * self.paso
        borde = (k <= 1) | (k >= len(self.desp) - 2)
        return R, borde

    def contorno(self, img, iteraciones=2):
        s = ndimage.gaussian_filter(img, self.suavizado)
        atip = np.zeros(len(self.phis), bool)
        Rv = None
        for _ in range(iteraciones):
            R, fuera = self._buscar(s)
            suave = ndimage.median_filter(R, size=9, mode="wrap")
            atip = (np.abs(R - suave) > 2.0) | fuera
            Rv = R.copy()
            Rv[atip] = np.nan
            if np.isfinite(Rv).sum() > 10:
                cx, cy, _ = _ajustar_circulo(Rv, self.phis, self.cx, self.cy)
                ok = np.isfinite(Rv)
                X = self.cx + Rv * np.cos(self.phis)
                Y = self.cy + Rv * np.sin(self.phis)
                ang = np.arctan2(Y[ok] - cy, X[ok] - cx) % (2 * np.pi)
                radio = np.hypot(X[ok] - cx, Y[ok] - cy)
                o = np.argsort(ang)
                self.rref = np.interp(self.phis, ang[o], radio[o], period=2 * np.pi)
                self.cx, self.cy = cx, cy
        frac = float(atip.mean())
        R = Rv
        if np.isnan(R).any() and frac < 0.5:
            ok = np.isfinite(R)
            R = np.interp(self.phis, self.phis[ok], R[ok], period=2 * np.pi)
        return R, (self.cx, self.cy), frac

    def inicializar(self, img, iteraciones=8):
        self.contorno(img, iteraciones)


# =============================================================================
# 4. CORRELACIÓN ANGULAR Y MODOS DE LEGENDRE
# =============================================================================

def xi_gamma(R):
    """Ξ(γ,t) por correlación circular con FFT.  R: (T, N) en píxeles.

        Ξ(γ,t) = (1/2π) ∫ dφ [ r(φ+γ) r(φ) − r̄²(t) ] / r̄²(t)

    Al usar la FFT, Ξ es periódica por construcción: Ξ(2π) = Ξ(0) exactamente.
    """
    rb = R.mean(axis=1, keepdims=True)
    F = np.fft.fft(R, axis=1)
    C = np.fft.ifft(F * np.conj(F), axis=1).real / R.shape[1]
    return (C - rb ** 2) / rb ** 2


def legendre_desde_xi(Xi, lmax):
    """ξ_l(t) = (2l+1)/2 ∫₀^π Ξ(γ,t) P_l(cos γ) sin γ dγ."""
    N = Xi.shape[1]
    g = np.arange(N // 2 + 1) * 2 * np.pi / N
    x, w = np.cos(g), np.sin(g)
    out = np.zeros((Xi.shape[0], lmax + 1))
    for l in range(lmax + 1):
        P = Lg.legval(x, [0] * l + [1])
        out[:, l] = (2 * l + 1) / 2 * _trapz(Xi[:, :N // 2 + 1] * P * w, g, axis=1)
    return out


def amplitudes_fourier(Xi, nmax):
    """a_n(t): coeficientes de coseno de Ξ(γ,t) (descomposición de Fourier)."""
    N = Xi.shape[1]
    return 2.0 / N * np.fft.fft(Xi, axis=1).real[:, :nmax + 1]


# =============================================================================
# 5. ESTADÍSTICA TEMPORAL
# =============================================================================

def autocorrelacion(x, max_lag):
    """ρ(τ) normalizada, restando el promedio temporal (definición estándar)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:max_lag] / (n - np.arange(max_lag))
    return c / c[0] if c[0] != 0 else c


def tau_integrado(x):
    """τ_int = 1 + 2 Σ ρ(k), sumando hasta el primer cruce por cero. En imágenes."""
    rho = autocorrelacion(x, max(2, len(x) // 4))
    s = 1.0
    for k in range(1, len(rho)):
        if rho[k] <= 0:
            break
        s += 2 * rho[k]
    return max(1.0, s)


def tau_exponencial(x, fps, max_lag=None):
    """Tiempo de relajación por ajuste exponencial de ρ(τ) = exp(−τ/τ_l). En segundos.

    Ajusta solo la parte inicial (hasta que ρ baja de 1/e² o cruza cero), que es
    donde la exponencial describe bien la relajación.
    """
    n = len(x)
    if max_lag is None:
        max_lag = max(4, n // 4)
    rho = autocorrelacion(x, max_lag)
    fin = 1
    for k in range(1, len(rho)):
        if rho[k] <= np.exp(-2.0):
            fin = k
            break
        fin = k
    if fin < 3:
        return np.nan
    t = np.arange(fin + 1) / fps
    y = rho[:fin + 1]
    ok = y > 0
    if ok.sum() < 3:
        return np.nan
    # ajuste lineal de ln ρ, ponderado por ρ (los primeros puntos pesan más)
    coef = np.polyfit(t[ok], np.log(y[ok]), 1, w=y[ok])
    return -1.0 / coef[0] if coef[0] < 0 else np.nan


def autocorr_formato_tripta(x):
    """C(τ) = (1/M) Σ_{t<M} ξ(t) ξ(t+τ), con M = T/2 y SIN restar el promedio.

    Es la definición que usa el código de los colaboradores. Se incluye solo para
    poder comparar archivo contra archivo; el análisis propio usa la de arriba.
    """
    T = len(x)
    M = T // 2
    n = 1 << int(np.ceil(np.log2(T + M)))
    c = np.fft.irfft(np.conj(np.fft.rfft(x[:M], n)) * np.fft.rfft(x, n), n)[:M]
    return c / M


# =============================================================================
# 6. AJUSTE ESTÁTICO:  κ Y Σ̃  DESDE ⟨ξ_l⟩
# =============================================================================

def xi_teorico(l, kappa, sigma):
    """⟨ξ_l⟩ de equipartición:

        ⟨ξ_l⟩ = (2l+1)/(4π) · k_BT / { κ (l−1)(l+2) [ l(l+1) + Σ̃ ] }

    κ en unidades de k_BT, Σ̃ adimensional.
    """
    l = np.asarray(l, dtype=float)
    return (2 * l + 1) / (4 * np.pi) / (kappa * (l - 1) * (l + 2) * (l * (l + 1) + sigma))


def ajustar_kappa(l, y, err):
    """χ² ponderado desde 9 puntos iniciales, para no caer en un mínimo local."""
    mejores = []
    for k0 in (10.0, 30.0, 100.0):
        for s0 in (0.0, 10.0, 100.0):
            try:
                p, cov = optimize.curve_fit(
                    xi_teorico, l, y, p0=(k0, s0), sigma=err, absolute_sigma=True,
                    bounds=([1.0, -5.9], [1e4, 1e5]), max_nfev=20000)
                chi2 = float(np.sum(((y - xi_teorico(l, *p)) / err) ** 2))
                mejores.append((chi2, p, cov, (k0, s0)))
            except Exception:
                pass
    if not mejores:
        return None, []
    mejores.sort(key=lambda m: m[0])
    return mejores[0], mejores


def perfil_kappa(l, y, err, kappas=None):
    """χ²(κ) minimizando sobre Σ̃ en cada κ. Muestra qué κ son compatibles."""
    if kappas is None:
        kappas = np.logspace(0, 3, 300)
    chi = []
    for k in kappas:
        f = lambda sg: np.sum(((y - xi_teorico(l, k, sg)) / err) ** 2)
        r = optimize.minimize_scalar(f, bounds=(-5.9, 1e4), method="bounded")
        chi.append(r.fun)
    return kappas, np.array(chi)


def intervalo_perfil(kappas, chi, escala=1.0):
    """Rango de κ con χ² ≤ χ²_min + escala. Devuelve (min, max, acotado_abajo, arriba)."""
    ok = chi <= chi.min() + escala
    k_ok = kappas[ok]
    return k_ok.min(), k_ok.max(), not ok[0], not ok[-1]


# =============================================================================
# 7. AJUSTE DINÁMICO:  κ DESDE LOS TIEMPOS DE RELAJACIÓN (Milner–Safran)
# =============================================================================

def tau_teorico(l, kappa_kT, sigma, R_um, eta_Pas, T_K=303.15):
    """Tiempo de relajación del modo l de una vesícula cuasi-esférica (Milner–Safran):

        τ_l = η R³ (2l+1)(2l²+2l−1) / { κ (l−1) l (l+1) (l+2) [ l(l+1) + Σ̃ ] }

    κ entra en k_BT y se convierte a julios. Devuelve τ_l en segundos.
    """
    kB = 1.380649e-23
    l = np.asarray(l, dtype=float)
    kappa_J = kappa_kT * kB * T_K
    R = R_um * 1e-6
    num = eta_Pas * R ** 3 * (2 * l + 1) * (2 * l ** 2 + 2 * l - 1)
    den = kappa_J * (l - 1) * l * (l + 1) * (l + 2) * (l * (l + 1) + sigma)
    return num / den


def ajustar_kappa_dinamico(l, tau, R_um, eta_Pas, sigma_fijo=None, T_K=303.15):
    """κ a partir de los τ_l medidos. Verificación independiente del ajuste estático.

    Si sigma_fijo no es None, se usa el Σ̃ del ajuste estático y solo se ajusta κ.
    """
    ok = np.isfinite(tau) & (tau > 0)
    if ok.sum() < 2:
        return None
    l_, t_ = np.asarray(l, float)[ok], np.asarray(tau, float)[ok]
    try:
        if sigma_fijo is None:
            f = lambda ll, k, s: np.log(tau_teorico(ll, k, s, R_um, eta_Pas, T_K))
            p, cov = optimize.curve_fit(f, l_, np.log(t_), p0=(30.0, 10.0),
                                        bounds=([1.0, -5.9], [1e4, 1e5]), max_nfev=20000)
            return p[0], float(np.sqrt(cov[0, 0])), p[1]
        f = lambda ll, k: np.log(tau_teorico(ll, k, sigma_fijo, R_um, eta_Pas, T_K))
        p, cov = optimize.curve_fit(f, l_, np.log(t_), p0=(30.0,),
                                    bounds=([1.0], [1e4]), max_nfev=20000)
        return p[0], float(np.sqrt(cov[0, 0])), sigma_fijo
    except Exception:
        return None


# =============================================================================
# 8. EXPORTACIÓN EN EL FORMATO DE LOS COLABORADORES
# =============================================================================

def exportar_formato_tripta(carpeta, rbar_px, Xi, L, nmax, cerrar_2pi=True):
    """Escribe los seis .txt con la misma estructura que los archivos de los
    colaboradores, para poder compararlos número por número.

        mean_radius.txt           r̄(t) en píxeles              (T valores)
        gamma.txt                 γ en radianes                (T × N+1)
        epsilon.txt               Ξ(γ,t)                       (T × N+1)
        fourier_amplitudes.txt    a_n(t)                       (T × nmax+1)
        legendre_amplitudes.txt   ξ_l(t)                       (T × nmax+1)
        time_auto_correlation.txt C_l(τ) sin restar promedio   (nmax+1 × T/2)
    """
    os.makedirs(carpeta, exist_ok=True)
    T, N = Xi.shape
    if cerrar_2pi:
        gam = np.arange(N + 1) * 2 * np.pi / N
        eps = np.c_[Xi, Xi[:, :1]]
    else:
        gam = np.arange(N) * 2 * np.pi / N
        eps = Xi
    four = amplitudes_fourier(Xi, nmax)
    np.savetxt(os.path.join(carpeta, "mean_radius.txt"), rbar_px, fmt="%.15e")
    np.savetxt(os.path.join(carpeta, "gamma.txt"), np.tile(gam, (T, 1)), fmt="%.10e",
               delimiter=",", header="Each row stores gamma data for each frame.",
               comments="")
    np.savetxt(os.path.join(carpeta, "epsilon.txt"), eps, fmt="%.10e", delimiter=",",
               header="Each row stores epsilon data for each frame.", comments="")
    np.savetxt(os.path.join(carpeta, "fourier_amplitudes.txt"), four, fmt="%.10e",
               delimiter=",", header="Each row stores amplitude data for each frame.",
               comments="")
    np.savetxt(os.path.join(carpeta, "legendre_amplitudes.txt"), L[:, :nmax + 1],
               fmt="%.10e", delimiter=",",
               header="Each row stores amplitude data for each frame.", comments="")
    C = np.array([autocorr_formato_tripta(L[:, l]) for l in range(nmax + 1)])
    np.savetxt(os.path.join(carpeta, "time_auto_correlation.txt"), C, fmt="%.10e",
               delimiter=",")


# =============================================================================
# 9. ANÁLISIS COMPLETO DE UN SEGMENTO
# =============================================================================

def extraer_contornos(video, inicio, fin, cfg, informar=print):
    """Detecta el contorno de cada imagen en [inicio, fin).

    Es la parte lenta del análisis (≈ 60 ms por imagen), así que se hace UNA sola
    vez por video y luego se reutiliza para todos los segmentos.

    Devuelve R (imágenes × direcciones, en píxeles) con NaN en las imágenes cuyo
    contorno no fue confiable, y los centros de cada imagen.
    """
    n_ang = cfg.N_ANG
    idx = np.arange(inicio, fin)
    T = len(idx)

    n_pl = min(cfg.N_PLANTILLA, T)
    sel = idx[np.linspace(0, T - 1, n_pl).astype(int)]
    media = video.promedio(sel)

    if cfg.CENTRO is None:
        cx, cy, rb = estimar_centro_y_radio(media)
    else:
        cx, cy = cfg.CENTRO
        rb = cfg.RADIO_APROX if cfg.RADIO_APROX else min(video.alto, video.ancho) / 4
    if cfg.RADIO_APROX:
        rb = cfg.RADIO_APROX
    cx, cy, rref = contorno_inicial(media, cx, cy, rb, n_ang, cfg.BORDE)
    informar(f"    centro ({cx:.1f}, {cy:.1f}) px, radio ~{rref.mean():.1f} px")

    # ¿Cabe la vesícula en el cuadro, con margen para buscar el borde?
    margen = 14.0           # lo que necesita el detector a cada lado del contorno
    rmax = rref.max() + margen
    fuera = [n for n, d in (("izquierda", cx - rmax), ("arriba", cy - rmax),
                            ("derecha", video.ancho - cx - rmax),
                            ("abajo", video.alto - cy - rmax)) if d < 0]
    if fuera:
        informar("    [!] la vesícula se sale del cuadro por: " + ", ".join(fuera))
        informar(f"        imagen {video.ancho}x{video.alto} px, centro "
                 f"({cx:.0f}, {cy:.0f}), radio {rref.mean():.0f} px")
        informar("        este video no sirve tal como está: hay que volver a "
                 "recortarlo con la vesícula completa y margen de 20-30 px")

    # Rodaje: el detector necesita unas pocas imágenes para asentarse sobre la
    # forma real. Se recorren sin guardar nada, así el contorno ya está convergido
    # cuando empieza el análisis. Sin esto, las primeras imágenes traen un radio
    # equivocado que contamina los modos y dispara el aviso de deriva.
    det = DetectorContorno(media, cx, cy, rref, cfg.SUAVIZADO)
    det.inicializar(video[idx[0]])
    n_rodaje = min(int(getattr(cfg, "IMAGENES_RODAJE", 20)), max(0, T - 50))
    for i in idx[:n_rodaje]:
        det.contorno(video[int(i)])
    if n_rodaje:
        informar(f"    {n_rodaje} imágenes de rodaje del detector")

    R = np.full((T, n_ang), np.nan)
    centros = np.full((T, 2), np.nan)
    paso_aviso = max(1, T // 20)
    t0 = _reloj()
    for j, i in enumerate(idx):
        r, c, frac = det.contorno(video[int(i)])
        if frac <= cfg.MAX_ATIPICOS and np.isfinite(r).all():
            R[j] = r
            centros[j] = c
        if (j + 1) % paso_aviso == 0 or j + 1 == T:
            hecho = j + 1
            rest = (_reloj() - t0) / hecho * (T - hecho)
            informar(f"    contornos {hecho}/{T}   (faltan ~{rest/60:.1f} min)")
    malas = int(np.isnan(R).any(axis=1).sum())
    if malas:
        informar(f"    {malas} imagen(es) con contorno dudoso")
    return R, centros


def _reloj():
    import time
    return time.time()


def analizar(video, inicio, fin, cfg, informar=print, R=None, centros=None):
    """Analiza las imágenes [inicio, fin) de un video. Devuelve un diccionario.

    Si se pasan `R` y `centros` ya calculados (por extraer_contornos), no vuelve a
    procesar las imágenes: solo hace el análisis, que es casi instantáneo.
    """
    if R is None:
        R, centros = extraer_contornos(video, inicio, fin, cfg, informar)

    buenas = np.isfinite(R).all(axis=1)
    descartadas = int((~buenas).sum())
    if buenas.sum() < 20:
        return {"error": "menos de 20 imágenes con contorno válido"}
    R = R[buenas]
    centros = centros[buenas] if centros is not None else None
    T = len(R)

    # --- forma fija: diagnóstico ANTES de cualquier corrección -------------
    # El contorno se descompone en   r(φ,t) = R̄ + u_fija(φ) + u_fluct(φ,t).
    # La teoría de Helfrich describe SOLO u_fluct. Aquí se mide cuánto de cada
    # modo viene de u_fija: una vesícula no esférica, pegada o deformada.
    R_crudo = R
    L_crudo = legendre_desde_xi(xi_gamma(R_crudo), cfg.L_MAX)
    forma_media = R_crudo.mean(axis=0)                    # R̄ + u_fija(φ)
    L_fija = legendre_desde_xi(xi_gamma(forma_media[None, :]), cfg.L_MAX)[0]
    med_crudo = L_crudo[:, 2:].mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_fija = np.where(med_crudo > 0, 100 * L_fija[2:] / med_crudo, np.nan)

    # --- corrección opcional: restar la forma fija -------------------------
    corregido = bool(getattr(cfg, "CORREGIR_FORMA_ESTATICA", False))
    if corregido:
        R = R_crudo - forma_media[None, :] + forma_media.mean()
        informar("    forma fija restada (CORREGIR_FORMA_ESTATICA = True)")

    # --- correlación angular y modos --------------------------------------
    Xi = xi_gamma(R)
    L = legendre_desde_xi(Xi, cfg.L_MAX)
    rbar_px = R_crudo.mean(axis=1)     # el radio se reporta siempre sin corregir
    R_um = float(rbar_px.mean() * cfg.PIXEL_UM)
    dur = T / cfg.FPS

    # --- estadística por modo ---------------------------------------------
    ll = np.arange(2, cfg.L_MAX + 1)
    med = L[:, 2:].mean(axis=0)
    desv = L[:, 2:].std(axis=0, ddof=1)
    tau_int = np.array([tau_integrado(L[:, l]) for l in ll])      # en imágenes
    N_ef = T / tau_int                                            # muestras independientes
    err = desv / np.sqrt(np.maximum(N_ef, 1.0))                   # error del promedio
    frac_neg = (L[:, 2:] < 0).mean(axis=0)

    # --- modos con señal ---------------------------------------------------
    # Un modo entra si su señal supera N_SIGMA veces su error y si no cambia de
    # signo demasiado a menudo. Cada modo se evalúa por separado: un modo flojo
    # en la mitad ya no bota a todos los que vienen después.
    n_sigma = float(getattr(cfg, "N_SIGMA_SENAL", 2.0))
    max_neg = float(getattr(cfg, "MAX_FRAC_NEGATIVA", 0.40))
    con_senal = (med > n_sigma * err) & (frac_neg < max_neg)

    if cfg.L_MAX_AJUSTE is None:
        sel_l = con_senal.copy()
        # tras dos modos seguidos sin señal se corta: más allá es ruido
        fallos = 0
        for i in range(len(ll)):
            if con_senal[i]:
                fallos = 0
            else:
                fallos += 1
                if fallos >= 2:
                    sel_l[i:] = False
                    break
    else:
        sel_l = con_senal & (ll <= cfg.L_MAX_AJUSTE)
        if not sel_l.any():                      # rango fijado a mano: respetarlo
            sel_l = ll <= cfg.L_MAX_AJUSTE
    sel_l &= ll >= cfg.L_MIN_AJUSTE
    if sel_l.sum() < 2 and getattr(cfg, "FORZAR_AJUSTE", True):
        # Ningún modo pasó el filtro. Se fuerzan los tres primeros para poder dar
        # un número con sus avisos, en vez de dejar el resultado vacío.
        sel_l = (ll >= cfg.L_MIN_AJUSTE) & (ll <= cfg.L_MIN_AJUSTE + 2)

    res = {
        "video": video.nombre, "inicio": int(inicio), "fin": int(fin),
        "imagenes": int(T), "duracion_s": dur, "radio_um": R_um,
        "descartadas": int(descartadas),
        "l": ll, "xi": med, "err": err, "desv": desv, "tau_int": tau_int,
        "N_ef": N_ef, "frac_neg": frac_neg, "sel_l": sel_l,
        "rbar_px": rbar_px, "Xi": Xi, "L": L, "centros": centros,
        "pct_forma_fija": pct_fija, "corregido": corregido,
        "xi_crudo": med_crudo,
        "avisos": [],
    }

    # --- ajuste estático ---------------------------------------------------
    n_sel = int(sel_l.sum())
    if n_sel < 2 and not cfg.FORZAR_AJUSTE:
        res["avisos"].append(f"solo {n_sel} modo(s) con señal: no se reporta κ")
        return res

    l_fit, y_fit, e_fit = ll[sel_l], med[sel_l], err[sel_l]
    if n_sel < 2:
        res["avisos"].append(f"solo {n_sel} modo(s) con señal: κ poco confiable")
        l_fit, y_fit, e_fit = ll[:3], med[:3], err[:3]

    mejor, todos = ajustar_kappa(l_fit, y_fit, e_fit)
    if mejor is None:
        res["avisos"].append("el ajuste no convergió")
        return res
    chi2, p, cov, _ = mejor
    gl = max(1, len(l_fit) - 2)
    res.update({
        "kappa": float(p[0]), "err_kappa": float(np.sqrt(cov[0, 0])),
        "sigma": float(p[1]), "err_sigma": float(np.sqrt(cov[1, 1])),
        "chi2": chi2, "gl": gl, "chi2_gl": chi2 / gl,
        "l_fit": l_fit, "n_modos": len(l_fit),
        "estable": len({round(m[1][0], 1) for m in todos[:5]}) == 1,
    })

    # --- perfil de χ²(κ): intervalo real de confianza ----------------------
    ks, chis = perfil_kappa(l_fit, y_fit, e_fit)
    kmin, kmax, ab, ar = intervalo_perfil(ks, chis)
    res.update({"perfil_k": ks, "perfil_chi": chis,
                "k_lo": kmin, "k_hi": kmax,
                "acotado_abajo": ab, "acotado_arriba": ar})
    if not ab:
        res["avisos"].append("χ² no acota κ por abajo: el valor es un límite superior")
    if not ar:
        res["avisos"].append("χ² no acota κ por arriba: el valor es un límite inferior")

    # --- ajuste dinámico (verificación independiente) ----------------------
    tau_s = np.array([tau_exponencial(L[:, l], cfg.FPS) for l in ll])
    res["tau_s"] = tau_s
    din = ajustar_kappa_dinamico(ll[sel_l], tau_s[sel_l], R_um, cfg.ETA_PAS,
                                 sigma_fijo=res["sigma"], T_K=cfg.T_KELVIN)
    if din is not None:
        res["kappa_din"], res["err_kappa_din"], _ = din

    # --- avisos de calidad --------------------------------------------------
    if res["N_ef"][sel_l].min() < 10:
        res["avisos"].append(
            f"solo {res['N_ef'][sel_l].min():.0f} configuraciones independientes "
            "en el modo más lento: usa un segmento más largo")
    if res["chi2_gl"] > 5:
        res["avisos"].append(f"χ²/gl = {res['chi2_gl']:.1f}: el modelo ajusta mal")
    # Forma fija: se compara contra 1/N_ef, que es lo que daría el muestreo finito
    # aunque la vesícula fuera perfectamente esférica. Si la fracción medida es
    # mucho mayor, la deformación es real y no un artefacto estadístico.
    esperado = 100.0 / np.maximum(res["N_ef"], 1.0)
    exceso = pct_fija - esperado
    if not corregido and np.nanmax(exceso[sel_l]) > 30:
        i = int(np.nanargmax(exceso[sel_l]))
        l_peor = int(ll[sel_l][i])
        res["avisos"].append(
            f"l={l_peor}: {pct_fija[sel_l][i]:.0f} % de forma fija frente al "
            f"{esperado[sel_l][i]:.0f} % que explicaría el muestreo. La vesícula tiene "
            "una deformación permanente: prueba CORREGIR_FORMA_ESTATICA = True")
    if corregido and np.nanmin(res["N_ef"][sel_l]) < 20:
        res["avisos"].append(
            "forma fija restada con pocas configuraciones independientes: "
            "se resta de más y κ queda sobreestimado")
    # Deriva: medianas del primer y del último 10 % del segmento. Usar la primera
    # y la última imagen sueltas haría saltar el aviso por un solo valor atípico.
    k = max(3, len(rbar_px) // 10)
    deriva = abs(np.median(rbar_px[-k:]) - np.median(rbar_px[:k])) / rbar_px.mean()
    res["deriva"] = float(deriva)
    if deriva > 0.02:
        res["avisos"].append(f"el radio cambia {100 * deriva:.1f} % entre el principio "
                             "y el final del segmento: ¿deriva de enfoque?")
    if not res.get("estable", True):
        res["avisos"].append("el ajuste depende del punto inicial")

    res["confiable"] = (not res["avisos"]) and res["chi2_gl"] < 5
    return res
