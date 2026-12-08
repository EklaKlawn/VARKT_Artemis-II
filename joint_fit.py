"""Кеплеровские дуги Кербина и Муны. Высота над текущим телом в метрах, время журнала в секундах."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Flyby:
    periapsis: float
    excess_speed: float
    periapsis_time: float
    radius: float
    mu: float
    rms: float

    def altitude(self, times):
        return hyperbolic_altitude(times, self.periapsis, self.excess_speed,
                                self.periapsis_time, self.radius, self.mu)


def hyperbolic_altitude(times, periapsis, excess_speed, periapsis_time, radius, mu):
    """Положительное a означает модуль большой полуоси гиперболы."""
    a = mu / excess_speed**2
    eccentricity = 1 + (radius + periapsis) / a
    mean_anomaly = (np.asarray(times) - periapsis_time) * np.sqrt(mu / a**3)
    anomaly = np.arcsinh(mean_anomaly / eccentricity)
    for _ in range(24):
        correction = ((eccentricity * np.sinh(anomaly) - anomaly - mean_anomaly) /
                      (eccentricity * np.cosh(anomaly) - 1))
        anomaly -= correction
        if np.max(np.abs(correction)) < 1e-12:
            break
    return a * (eccentricity * np.cosh(anomaly) - 1) - radius


def fit_flyby(rows, radius, mu):
    """Оцениваем три параметра только по высотам внутри сферы влияния Муны."""
    if len(rows) < 6:
        raise ValueError("Для расчёта облёта нужны точки на обеих ветвях.")
    times = np.array([r.time for r in rows])
    heights = np.array([r.altitude for r in rows])
    i = int(np.argmin(heights))
    if not 1 < i < len(rows) - 2:
        raise ValueError("В журнале отсутствует одна из ветвей облёта.")
    p = np.array([heights[i], 400.0, times[i]])
    perturbations = np.array([10.0, 0.1, 0.2])

    def residual(parameters):
        return hyperbolic_altitude(times, *parameters, radius, mu) - heights

    p = fit_parameters(p, perturbations, residual,
                    lambda x: x[0] > 0 and x[1] > 0 and times[0] < x[2] < times[-1])
    return Flyby(*map(float, p), radius, mu, float(np.sqrt(np.mean(residual(p)**2))))


def fit_parameters(p, perturbations, residual, valid):
    """Локальный метод наименьших квадратов с проверкой допустимости орбиты."""
    for _ in range(35):
        error = residual(p)
        jacobian = np.column_stack([
            (residual(p + unit) - residual(p - unit)) / (2 * delta)
            for unit, delta in zip(np.diag(perturbations), perturbations)
        ])
        update = np.linalg.lstsq(jacobian, -error, rcond=None)[0]
        if np.max(np.abs(update) / perturbations) < 1e-6:
            break
        for fraction in (1, .5, .25, .125, .0625, .03125):
            trial = p + fraction * update
            if valid(trial) and np.linalg.norm(residual(trial)) < np.linalg.norm(error):
                p = trial
                break
        else:
            break
    return p


@dataclass(frozen=True)
class EllipticArc:
    peri_radius: float
    apo_radius: float
    peri_time: float
    radius: float
    mu: float
    rms: float

    def altitude(self, times):
        return elliptic_altitude(times, self.peri_radius, self.apo_radius,
                                self.peri_time, self.radius, self.mu)


def elliptic_altitude(times, peri_radius, apo_radius, peri_time, radius, mu):
    a = (peri_radius + apo_radius) / 2
    e = 1 - peri_radius / a
    mean = (np.asarray(times) - peri_time) * np.sqrt(mu / a**3)
    mean = (mean + np.pi) % (2 * np.pi) - np.pi
    # E - e sin E монотонна. Бисекция устойчива и при большом эксцентриситете.
    lo, hi = mean - e, mean + e
    for _ in range(48):
        anomaly = (lo + hi) / 2
        lower = anomaly - e * np.sin(anomaly) < mean
        lo, hi = np.where(lower, anomaly, lo), np.where(lower, hi, anomaly)
    return a * (1 - e * np.cos((lo + hi) / 2)) - radius


def fit_kerbin_arc(rows, radius, mu, inbound):
    if len(rows) < 6:
        raise ValueError("Для кеплеровской дуги у Кербина недостаточно отсчётов.")
    times = np.array([r.time for r in rows])
    heights = np.array([r.altitude for r in rows])
    near = rows[-1] if inbound else rows[0]
    p = np.array([radius + .5 * near.altitude, 1.25 * (radius + max(heights)),
                  near.time + (40 if inbound else -40)])
    def residual(parameters):
        return elliptic_altitude(times, *parameters, radius, mu) - heights
    p = fit_parameters(p, np.array([25., 250., .2]), residual,
                       lambda x: 0 < x[0] < x[1])
    return EllipticArc(*map(float, p), radius, mu, float(np.sqrt(np.mean(residual(p)**2))))
