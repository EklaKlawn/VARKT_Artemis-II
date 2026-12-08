"""Полёт «Ориона» в KSP. Время в секундах, остальные величины в единицах СИ."""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
from joint_fit import EllipticArc, Flyby, fit_kerbin_arc, fit_flyby

PROJECT = Path(__file__).resolve().parent
FLIGHT = PROJECT / "ksp_flight_data.csv"
VEHICLE = PROJECT / "кннк.craft"
R, MU = 600_000.0, 3.5316e12
R_MUN, MU_MUN = 200_000.0, 6.5138398e10
OMEGA = 2 * math.pi / 21_549.425
G_STD, AIR_LIMIT = 9.80665, 70_000.0

DENSITY_KG_UNIT = {
    "LiquidFuel": 5.0, "Oxidizer": 5.0, "SolidFuel": 7.5,
    "MonoPropellant": 4.0, "Ablator": 1.0, "ElectricCharge": 0.0,
}
# Сухие массы по каталогу для исходной 28-детальной сборки, кг.
DRY_KG = {
    "mk1pod.v2": 800, "parachuteSingle": 100, "HeatShield1": 100,
    "Decoupler.1": 40, "fuelTank": 250, "liquidEngine3.v2": 500,
    "Size1p5.Size1.Adapter.01": 375, "Size1p5.Tank.01": 137.5,
    "Size1p5.Tank.02": 275, "SSME": 4000, "winglet": 37,
    "radialDecoupler": 25, "solidBooster1-1": 1500, "noseCone": 30,
    "CanardController": 100, "strutConnector": 50,
}


@dataclass(frozen=True)
class Craft:
    count: int
    amounts: dict[str, float]
    dry: float
    booster_dry: float

    @property
    def mass(self):
        return self.dry + sum(DENSITY_KG_UNIT[name] * n for name, n in self.amounts.items())


def read_craft(path):
    """Считываем только блоки ресурсов деталей, игнорируя модули и инвентарь."""
    text = Path(path).read_text(encoding="utf-8-sig")
    blocks = re.split(r"(?m)^PART\s*\n\{", text)[1:]
    names, links = {}, {}
    for block in blocks:
        ident = re.search(r"(?m)^\tpart = (\S+)", block).group(1)
        names[ident] = ident.rsplit("_", 1)[0]
        links[ident] = re.findall(r"(?m)^\tlink = (\S+)", block)
    unknown = set(names.values()) - DRY_KG.keys()
    if unknown:
        raise ValueError("Добавьте сухую массу деталей: " + ", ".join(sorted(unknown)))
    def branch_mass(ident):
        return DRY_KG[names[ident]] + sum(branch_mass(child) for child in links[ident])
    boosters = [ident for ident, name in names.items() if name == "solidBooster1-1"]
    if len(boosters) != 2 or list(names.values()).count("SSME") != 1:
        raise ValueError("Профиль тяги рассчитан на два Thumper и один Vector.")
    dry = sum(DRY_KG[name] for name in names.values())
    dropped = sum(branch_mass(ident) for ident in boosters)
    amounts = {}
    for match in re.finditer(r"(?m)^\tRESOURCE\s*\n\s*\{([^{}]*)\}", text):
        fields = dict(re.findall(r"(?m)^\s*(\w+) = (.*?)\s*$", match[1]))
        name = fields["name"]
        if name not in DENSITY_KG_UNIT:
            raise ValueError(f"Неизвестная плотность ресурса {name}")
        amounts[name] = amounts.get(name, 0.0) + float(fields["amount"])
    if not {"LiquidFuel", "Oxidizer", "SolidFuel"}.issubset(amounts):
        raise ValueError("В конструкции отсутствуют ожидаемые топливные ресурсы.")
    return Craft(len(names), amounts, dry, dropped)


COLUMNS = ("Time", "Altitude", "Vertical Velocity", "Horizontal Velocity", "Total Velocity",
           "Drag", "Displacement", "Engine Thrust", "Vacuum Thrust", "Air Temperature",
           "Mass", "Pitch", "Heading", "Roll")


@dataclass(frozen=True)
class Sample:
    time: float
    altitude: float
    vertical: float
    horizontal: float
    speed: float
    drag: float
    displacement: float
    thrust: float
    vacuum_thrust: float
    temperature: float
    mass: float
    pitch: float
    heading: float
    roll: float


def read_flight(path):
    rows = []
    repeats = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("В журнале отсутствуют каналы: " + ", ".join(sorted(missing)))
        for number, record in enumerate(reader, 2):
            try:
                values = [float(record[key]) for key in COLUMNS]
            except (TypeError, ValueError) as err:
                raise ValueError(f"Некорректное число в строке {number}.") from err
            row = Sample(*values)
            if not all(map(math.isfinite, values)) or row.mass <= 0 or min(row.speed, row.drag, row.thrust) < 0:
                raise ValueError(f"Некорректное измерение в строке {number}.")
            if rows and row == rows[-1]:
                repeats += 1
                continue
            if rows and row.time <= rows[-1].time:
                raise ValueError(f"Неоднозначная отметка времени в строке {number}.")
            rows.append(row)
    if len(rows) < 3:
        raise ValueError("Недостаточно строк для разбора полёта.")
    return rows, repeats


@dataclass(frozen=True)
class Burn:
    first: int
    last: int


@dataclass(frozen=True)
class Events:
    burns: list[Burn]
    separations: list[int]
    core: Burn
    exit_atmosphere: int
    parking_start: int
    transfer: Burn
    trim_end: int
    mun_in: int
    mun_out: int
    closest: int
    entries: list[int]
    contact: int


def find_events(rows):
    burns = []
    for on, indices in groupby(range(len(rows)), key=lambda i: rows[i].thrust > 0):
        indices = list(indices)
        if on:
            burns.append(Burn(indices[0], indices[-1]))
    switches, separations, upward, downward = [], [], [], []
    for i, (left, right) in enumerate(zip(rows, rows[1:]), 1):
        dt = right.time - left.time
        dh = right.altitude - left.altitude
        # Смена начала отсчёта даёт скачок в тысячи километров за один интервал.
        plausible = 2 * max(abs(left.vertical), abs(right.vertical), 100.0) * dt
        if abs(dh) > max(1e6, plausible):
            switches.append((i, dh))
            continue
        if dt < 3 and left.mass - right.mass > .05 * left.mass:
            separations.append(i)
        if left.altitude < AIR_LIMIT <= right.altitude:
            upward.append(i)
        if left.altitude >= AIR_LIMIT > right.altitude:
            downward.append(i)
    if len(switches) != 2 or not switches[0][1] < 0 < switches[1][1]:
        raise ValueError("Нужны обе смены отсчёта Кербин — Муна — Кербин.")
    mun_in, mun_out = (x[0] for x in switches)
    entries = [i for i in downward if i >= mun_out]
    outbound = [b for b in burns if b.last < mun_in]
    stages = [i for i in separations if i < mun_in]
    if not upward or not entries or len(stages) < 2 or len(outbound) < 3:
        raise ValueError("Журнал не охватывает ступени, разгон к Муне и возвращение.")
    core = next((b for b in outbound if b.first >= stages[0]), None)
    pairs = [(a, b) for a, b in zip(outbound, outbound[1:]) if a.first >= stages[1]]
    if not pairs or core is None:
        raise ValueError("Не удалось выделить центральную ступень и опорную орбиту.")
    parked, transfer = max(pairs, key=lambda pair: rows[pair[1].first].time - rows[pair[0].last].time)
    contact = next((i for i in range(entries[-1], len(rows)) if rows[i].altitude <= 0), None)
    if contact is None:
        raise ValueError("Журнал заканчивается до пересечения уровня моря.")
    closest = min(range(mun_in, mun_out), key=lambda i: rows[i].altitude)
    return Events(burns, separations, core, upward[0], parked.last + 1, transfer,
                  outbound[-1].last, mun_in, mun_out, closest, entries, contact)


def crossing_time(a, b, level):
    return a.time + (b.time - a.time) * (level - a.altitude) / (b.altitude - a.altitude)


def characteristic_velocity(rows):
    return sum((a.thrust / a.mass + b.thrust / b.mass) * (b.time - a.time) / 2
               for a, b in zip(rows, rows[1:]))


def density(height):
    return 1.225 * math.exp(-max(0.0, height) / 7060.0) if height < AIR_LIMIT else 0.0


def area_for_stage(rows):
    """Постоянное CᴅS по измеренной силе и q = ρv²/2 с учётом длины интервала."""
    q = np.array([.5 * density(r.altitude) * r.speed**2 for r in rows])
    drag = np.array([r.drag for r in rows])
    times = np.array([r.time for r in rows])
    weights = np.gradient(times)
    return float(np.sum(weights * q * drag) / np.sum(weights * q**2))


def rk4(state, time, step, rhs):
    k1 = rhs(time, state)
    k2 = rhs(time + step/2, state + step*k1/2)
    k3 = rhs(time + step/2, state + step*k2/2)
    k4 = rhs(time + step, state + step*k3)
    return state + step*(k1 + 2*k2 + 2*k3 + k4)/6


def projections(row):
    pitch = math.radians(row.pitch)
    heading = math.radians(row.heading)
    return np.array([row.thrust * math.sin(pitch),
                     row.thrust * math.cos(pitch) * math.sin(heading),
                     row.thrust])


@dataclass(frozen=True)
class ModelPoint:
    time: float
    altitude: float
    speed: float
    mass: float
    angle: float
    displacement: float
    drag: float


def simulate_ascent(rows, events, craft, areas, step):
    begin = 0
    end = events.core.last + 1
    start = rows[begin]
    state = np.array([start.altitude, 0.0, start.vertical,
                      start.horizontal + OMEGA * (R + start.altitude), start.mass])
    separations = set(events.separations)
    booster_drop = events.separations[0]
    points = []

    for i in range(begin, end + 1):
        row = rows[i]
        h, phi, u, w, mass = state
        east = w - OMEGA * (R + h)
        speed = math.hypot(u, east)
        area = areas[0 if i < booster_drop else 1]
        drag = .5 * density(h) * speed**2 * area
        ground_angle = phi - OMEGA * (row.time - start.time)
        chord = 2 * (R + start.altitude) * abs(math.sin(ground_angle / 2))
        points.append(ModelPoint(row.time, h, speed, mass, math.degrees(math.atan2(u, east)), chord, drag))
        if i == end:
            break
        following = rows[i + 1]
        separates = i + 1 in separations
        left = projections(row)
        right = left if separates else projections(following)
        span = following.time - row.time
        isp_sea, isp_vac = (175, 210) if i < booster_drop else (295, 315)

        def rhs(time, y):
            height, _, radial, tangential, current_mass = y
            radius = R + height
            air_east = tangential - OMEGA * radius
            air_speed = math.hypot(radial, air_east)
            up_thrust, east_thrust, thrust = left + (right-left) * ((time-row.time)/span)
            drag_factor = .5 * density(height) * area * air_speed
            isp = isp_vac + (isp_sea-isp_vac) * math.exp(-max(0.0, height)/6290)
            dm = -thrust / (G_STD * isp)
            radial_acc = tangential**2/radius - MU/radius**2 + (up_thrust - drag_factor*radial)/current_mass
            east_acc = -radial*tangential/radius + (east_thrust - drag_factor*air_east)/current_mass
            return np.array([radial, tangential/radius, radial_acc, east_acc, dm])

        count = max(1, math.ceil(span / step))
        for sub in range(count):
            state = rk4(state, row.time + sub * span/count, span/count, rhs)
        if separates:
            state[4] -= craft.booster_dry
    return points


@dataclass(frozen=True)
class HeightPoint:
    time: float
    altitude: float


def integrate_descent(rows):
    """Проверка показаний высотомера по интегралу измеренной вертикальной скорости."""
    height = rows[0].altitude
    points = [HeightPoint(rows[0].time, height)]
    for left, right in zip(rows, rows[1:]):
        height += (left.vertical + right.vertical) * (right.time - left.time) / 2
        points.append(HeightPoint(right.time, height))
    return points


@dataclass
class Analysis:
    rows: list[Sample]
    repeats: int
    craft: Craft
    events: Events
    areas: tuple[float, float]
    ascent: list[ModelPoint]
    entry: list[HeightPoint]
    outbound: EllipticArc
    flyby: Flyby
    inbound: EllipticArc


def analyse(csv_path=FLIGHT, craft_path=VEHICLE, step=.2):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Шаг интегрирования должен быть положительным.")
    rows, repeats = read_flight(csv_path)
    craft = read_craft(craft_path)
    events = find_events(rows)
    sep, cut = events.separations[0], events.core.last
    areas = (area_for_stage(rows[:sep]), area_for_stage(rows[sep:cut+1]))
    ascent = simulate_ascent(rows, events, craft, areas, step)
    entry = integrate_descent(rows[events.entries[0]-1:events.contact+1])
    outbound = fit_kerbin_arc(rows[events.trim_end+1:events.mun_in], R, MU, inbound=False)
    inbound = fit_kerbin_arc(rows[events.mun_out:events.entries[0]], R, MU, inbound=True)
    flyby = fit_flyby(rows[events.mun_in:events.mun_out], R_MUN, MU_MUN)
    return Analysis(rows, repeats, craft, events, areas, ascent, entry, outbound, flyby, inbound)
