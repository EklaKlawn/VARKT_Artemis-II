"""Подробный расчёт полёта «Ориона» по журналу KSP."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np
import flight_model as fm
from report_plots import BLUE, ORANGE, TEAL, appendix_figures, plot, report_figures, write_outputs


def coasts(flight):
    e = flight.events
    return [
        (e.trim_end+1, e.mun_in, flight.outbound),
        (e.mun_in, e.mun_out, flight.flyby),
        (e.mun_out, e.entries[0], flight.inbound),
    ]


def metrics(flight):
    rows, e = flight.rows, flight.events
    lunar = rows[e.mun_in:e.mun_out]
    parking = rows[e.parking_start:e.transfer.first]
    coast = rows[e.trim_end+1:e.entries[0]]
    first_entry, end = e.entries[0], e.contact
    reentry_burns = [b for b in e.burns if first_entry <= b.first < end]
    return {
        "source_rows":len(rows)+flight.repeats, "unique_times":len(rows), "exact_repeats":flight.repeats,
        "clock_s":[rows[0].time,rows[-1].time],
        "median_step_s":median(b.time-a.time for a,b in zip(rows,rows[1:])),
        "max_step_s":max(b.time-a.time for a,b in zip(rows,rows[1:])),
        "craft":{"parts":flight.craft.count,"nominal_mass_kg":flight.craft.mass,
                 "first_measured_mass_kg":rows[0].mass,"empty_boosters_kg":flight.craft.booster_dry},
        "separations":[{"time_bracket_s":[rows[i-1].time,rows[i].time],
                        "mass_before_after_kg":[rows[i-1].mass,rows[i].mass]} for i in e.separations],
        "powered_intervals_s":[[rows[b.first].time,rows[b.last].time] for b in e.burns],
        "first_vector_s":[rows[e.core.first].time,rows[e.core.last].time],
        "ascent_points":len(flight.ascent), "effective_area_m2":flight.areas,
        "ascent_rmse":{field:float(np.sqrt(np.mean([
            (getattr(m,field)-getattr(s,field))**2 for m,s in zip(flight.ascent,rows)
        ]))) for field in ("altitude","speed","mass","displacement","drag")},
        "exit_atmosphere_s":fm.crossing_time(rows[e.exit_atmosphere-1],rows[e.exit_atmosphere],fm.AIR_LIMIT),
        "parking_height_m":[min(x.altitude for x in parking),max(x.altitude for x in parking)],
        "main_transfer_s":[rows[e.transfer.first].time,rows[e.transfer.last].time],
        "transfer_last_thrust_s":rows[e.trim_end].time,
        "transfer_characteristic_velocity_m_s":fm.characteristic_velocity(rows[e.transfer.first-1:e.trim_end+2]),
        "coast_thrust_max_n":max(r.thrust for r in coast),
        "coast_mass_range_kg":[min(r.mass for r in coast),max(r.mass for r in coast)],
        "mun_frames_brackets_s":[[rows[i-1].time,rows[i].time] for i in (e.mun_in,e.mun_out)],
        "mun_rows":len(lunar), "sampled_closest":{"time_s":rows[e.closest].time,"altitude_m":rows[e.closest].altitude},
        "orbits":{"kerbin_out":asdict(flight.outbound),"mun":asdict(flight.flyby),"kerbin_in":asdict(flight.inbound)},
        "return_entry_s":[fm.crossing_time(rows[i-1],rows[i],fm.AIR_LIMIT) for i in e.entries],
        "return_powered_intervals_s":[[rows[b.first].time,rows[b.last].time] for b in reentry_burns],
        "contact_bracket_s":[rows[end-1].time,rows[end].time],"speed_before_contact_m_s":rows[end-1].speed,
        "descent_integral_at_contact_m":flight.entry[-1].altitude,
        "peak_drag":{"time_s":max(rows,key=lambda x:x.drag).time,"force_n":max(r.drag for r in rows)},
    }


def phase_name(i, e):
    if i < e.separations[0]:
        return "ускорители"
    if i <= e.core.last:
        return "первый разгон Vector"
    if i < e.parking_start:
        return "выход на опорную орбиту"
    if i < e.transfer.first:
        return "опорная орбита"
    if i <= e.trim_end:
        return "разгон к Муне"
    if i < e.mun_in:
        return "перелёт к Муне"
    if i < e.mun_out:
        return "облёт Муны"
    if i < e.entries[0]:
        return "возвращение к Кербину"
    if i < e.contact:
        return "атмосферный спуск"
    return "приводнение"


def write_comparison(source, target, flight):
    rows, e = flight.rows, flight.events
    states = {}
    derived = ["body","phase","ascent_altitude_m","ascent_speed_m_s","ascent_mass_kg",
               "ascent_path_angle_deg","ascent_displacement_m","ascent_drag_n",
               "conic_altitude_m","descent_integrated_altitude_m"]
    for i, row in enumerate(rows):
        states[row.time] = {"body":"Муна" if e.mun_in <= i < e.mun_out else "Кербин",
                            "phase":phase_name(i,e)}
    for point in flight.ascent:
        estimates = (point.altitude, point.speed, point.mass, point.angle, point.displacement, point.drag)
        states[point.time].update(zip(derived[2:8],estimates))
    for start, stop, orbit in coasts(flight):
        times = [r.time for r in rows[start:stop]]
        for t,h in zip(times,orbit.altitude(times)):
            states[t]["conic_altitude_m"] = h
    for point in flight.entry:
        states[point.time]["descent_integrated_altitude_m"] = point.altitude
    with source.open(encoding="utf-8-sig",newline="") as src, target.open("w",encoding="utf-8-sig",newline="") as out:
        reader = csv.DictReader(src)
        inputs = [key for key in reader.fieldnames if key not in derived]
        writer = csv.DictWriter(out,fieldnames=inputs+derived)
        writer.writeheader()
        for row in reader:
            measured = {key:row[key] for key in inputs}
            calculated = {k:(f"{v:.6f}" if isinstance(v,(float,np.floating)) else v)
                          for k,v in states[float(row["Time"])].items()}
            writer.writerow({**measured,**calculated})


def full_outputs(out, source, flight):
    report_figures(out,flight)
    appendix_figures(out,flight)
    labels = [("Кербин: отлёт",BLUE),("Муна",TEAL),("Кербин: возврат",ORANGE)]
    curves = []
    for (begin,end,orbit),(label,colour) in zip(coasts(flight),labels):
        times = np.linspace(flight.rows[begin].time,flight.rows[end-1].time,400)
        curves.append((label,list(zip(times/3600,orbit.altitude(times)/1000)),colour,"line"))
    plot(out/"mission.png",curves,"Время полёта, ч","Высота над текущим телом, км",size=(1200,540),zero_y=True)
    write_comparison(source,out/"ksp_flight_comparison.csv",flight)
    (out/"results.json").write_text(json.dumps(metrics(flight),ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                                    encoding="utf-8")


def build(csv_path,craft_path,out,step=.2):
    source, destination = Path(csv_path), Path(out)
    generated = destination/"ksp_flight_comparison.csv"
    if source.resolve()==generated.resolve() or (generated.exists() and source.samefile(generated)):
        raise ValueError("Исходный журнал и сравнительная таблица должны иметь разные пути.")
    flight = fm.analyse(source,craft_path,step)
    write_outputs(destination,lambda target: full_outputs(target,source,flight))
    return metrics(flight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=fm.FLIGHT)
    parser.add_argument("--craft",type=Path,default=fm.VEHICLE)
    parser.add_argument("--out",type=Path,default=fm.PROJECT/"Графики_Артемида-2")
    parser.add_argument("--step",type=float,default=.2)
    args = parser.parse_args()
    result = build(args.csv,args.craft,args.out,args.step)
    print(f"Обработано {result['source_rows']} строк, {result['unique_times']} разных моментов времени.")
    print("Рисунки и результаты:",args.out)


if __name__ == "__main__":
    main()
