"""Рисунки главы 3 и приложения к отчёту об «Орионе». Запуск: python report_plots.py."""
from __future__ import annotations

import argparse
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flight_model as fm

BLUE, ORANGE, TEAL = "#246290", "#AD502C", "#307568"
INK, GRID, GREY = "#192E3C", "#D7E0E2", "#526773"


@lru_cache(maxsize=12)
def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Для подписей нужен шрифт Arial или DejaVu Sans.")


def ticks(lo, hi, count):
    scale = 10 ** math.floor(math.log10(max(hi - lo, 1e-8) / count))
    step = next(m * scale for m in (1, 2, 2.5, 5, 10) if m * scale >= (hi - lo) / count)
    return [step * i for i in range(math.ceil(lo/step-1e-9), math.floor(hi/step+1e-9)+1)]


def fmt(number):
    return f"{number:,.3f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")


def extent(values, zero=False):
    lo, hi = min(values), max(values)
    pad = max(.04 * (hi-lo), abs(hi)*.003, .001)
    return (0.0 if zero and lo >= 0 else lo-pad, hi+pad)


def series(rows, x, y, xscale=1.0, yscale=1.0):
    return [(getattr(r, x) * xscale, getattr(r, y) * yscale) for r in rows]


def plot(path, curves, xlab, ylab, *, size=(710, 425), zero_x=False, zero_y=False,
         level=None, bands=()):
    width, height = size
    wide = width > 800
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    L, R, T, B = (112 if wide else 85), width-36, (94 if wide else 82), height-65
    tickfont, labelfont = font(22 if wide else 20), font(24 if wide else 22)
    points = [pt for _, pairs, _, _ in curves for pt in pairs]
    xl, xr = extent([x for x, _ in points], zero_x)
    ys = [y for _, y in points]
    if level is not None:
        ys.append(level)
    yl, yr = extent(ys, zero_y)

    def xy(x, y):
        return L+(x-xl)*(R-L)/(xr-xl), B-(y-yl)*(B-T)/(yr-yl)
    if bands:
        for a, b in bands:
            d.rectangle((xy(a,yr)[0],T,xy(b,yr)[0],B), fill="#E0EEE7")
    for x in ticks(xl,xr,7):
        px = xy(x,yl)[0]
        d.line((px,T,px,B), fill=GRID, width=2)
        d.text((px,B+7),fmt(x),anchor="mt",font=tickfont,fill=GREY)
    for y in ticks(yl,yr,6):
        py = xy(xl,y)[1]
        d.line((L,py,R,py),fill=GRID,width=2)
        d.text((L-8,py),fmt(y),anchor="rm",font=tickfont,fill=GREY)
    if level is not None:
        py = xy(xl,level)[1]
        for x in range(L,R,21):
            d.line((x,py,min(R,x+12),py),fill=GREY,width=3)
    d.line([(L,T),(L,B),(R,B)],fill=GREY,width=2)
    d.text((L,T-12),ylab,anchor="ls",font=labelfont,fill=INK)
    d.text(((L+R)/2,height-10),xlab,anchor="ms",font=labelfont,fill=INK)
    lx = L
    for label, pairs, colour, style in curves:
        coords = [xy(x,y) for x,y in pairs]
        if style == "line":
            if len(coords)>1:
                d.line(coords,fill=colour,width=4,joint="curve")
            d.line((lx,27,lx+27,27),fill=colour,width=4)
        else:
            stride = 1 if style == "all" else max(1,math.ceil(len(coords)/46))
            show = set(range(0,len(coords),stride))
            if coords:
                show.update((0,len(coords)-1))
                # Сохраняем обе стороны скачка и пик даже на прореженном рисунке.
                extremes = [min(range(len(pairs)),key=lambda i:pairs[i][1]),
                            max(range(len(pairs)),key=lambda i:pairs[i][1])]
                if len(pairs)>1:
                    extremes.append(max(range(1,len(pairs)),key=lambda i:abs(pairs[i][1]-pairs[i-1][1])))
                for i in extremes:
                    show.update(range(max(0,i-1),min(len(pairs),i+2)))
            for i in sorted(show):
                x,y = coords[i]
                d.ellipse((x-3.8,y-3.8,x+3.8,y+3.8),fill="white",outline=colour,width=2)
            d.ellipse((lx+5,22,lx+15,32),fill="white",outline=colour,width=3)
        d.text((lx+34,27),label,anchor="lm",font=tickfont,fill=INK)
        lx += 34+d.textlength(label,font=tickfont)+25
    if bands:
        d.rectangle((lx,18,lx+20,34),fill="#E0EEE7",outline=TEAL)
        d.text((lx+27,27),"Двигатель включён",anchor="lm",font=tickfont,fill=INK)
    im.save(path,dpi=(220,220))


def report_figures(out, flight):
    model = flight.ascent
    samples = flight.rows[:len(model)]
    heights = series(model, "time", "altitude", yscale=.001)
    recorded = series(samples, "time", "altitude", yscale=.001)
    plot(out / "g1.png", [
        ("Модель", heights, BLUE, "line"),
        ("KSP", recorded, ORANGE, "mark"),
    ], "Время, с", "Высота, км", zero_x=True, zero_y=True)
    for filename, field, ylabel, scale in [
        ("g2.png", "speed", "Скорость, м/с", 1.0),
        ("g3.png", "mass", "Масса, т", .001),
        ("g6.png", "drag", "Сопротивление, кН", .001),
    ]:
        plot(out / filename, [
            ("Модель", series(model,"time",field,yscale=scale), BLUE,"line"),
            ("KSP", series(samples,"time",field,yscale=scale), ORANGE,"mark"),
        ], "Время, с", ylabel, zero_x=True, zero_y=field!="mass")
    plot(out / "g4.png", [
        ("Модель", series(model,"time","angle"), BLUE,"line"),
        ("Тангаж KSP", series(samples,"time","pitch"), ORANGE,"mark"),
    ], "Время, с", "Угол к горизонту, °", zero_x=True)
    plot(out / "g5.png", [
        ("Модель", series(model,"displacement","altitude",.001,.001), BLUE,"line"),
        ("KSP", series(samples,"displacement","altitude",.001,.001), ORANGE,"mark"),
    ], "Смещение от старта, км", "Высота, км", zero_x=True, zero_y=True)


def appendix_figures(out, flight):
    r, e = flight.rows, flight.events
    start = [s for s in r if s.time <= r[0].time+12]
    plot(out/"a2.png",[("Скорость KSP",series(start,"time","speed"),ORANGE,"all")],
         "Время полёта, с","Скорость, м/с",size=(1200,480),zero_y=True)
    drop = r[e.separations[0]].time
    separation = [s for s in r if abs(s.time-drop)<=4]
    plot(out/"a3.png", [("Масса KSP",series(separation,"time","mass",yscale=.001),ORANGE,"all")],
         "Время полёта, с","Масса, т",size=(1200,545))
    exit_time = r[e.exit_atmosphere].time
    exit_rows = [s for s in r if abs(s.time-exit_time)<=18]
    plot(out/"a4.png",[("Высотомер KSP",series(exit_rows,"time","altitude",yscale=.001),ORANGE,"mark")],
         "Время полёта, с","Высота над Кербином, км",size=(1200,480),level=70)
    lunar = r[e.mun_in:e.mun_out]
    times = np.linspace(lunar[0].time,lunar[-1].time,450)
    plot(out/"a5.png", [("Гипербола",list(zip(times/3600,flight.flyby.altitude(times)/1000)),BLUE,"line"),
                         ("Высотомер KSP",series(lunar,"time","altitude",1/3600,.001),ORANGE,"all")],
         "Время полёта, ч","Высота над Муной, км",size=(1200,540),zero_y=True)
    entered = e.entries[0]
    t0 = fm.crossing_time(r[entered-1],r[entered],fm.AIR_LIMIT)
    def minutes(t):
        return (t-t0)/60
    def heights(rows):
        return [(minutes(s.time),s.altitude/1000) for s in rows]
    burns = [(minutes(r[b.first].time),minutes(r[b.last].time)) for b in e.burns
             if entered <= b.first < e.contact]
    plot(out/"a6.png", [("По вертикальной скорости",heights(flight.entry),BLUE,"line"),
                         ("Высотомер KSP",heights(r[entered-1:e.contact+1]),ORANGE,"mark")],
         "Время от входа в атмосферу, мин","Высота над Кербином, км",
         size=(1200,480),bands=burns)


def write_outputs(destination, build):
    """Публикуем готовые файлы после построения всего комплекта."""
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as folder:
        staged = Path(folder)
        build(staged)
        files = list(staged.iterdir())
        backup = staged/"previous"
        backup.mkdir()
        replaced = []
        try:
            for file in files:
                target = destination/file.name
                if target.exists():
                    shutil.copy2(target,backup/file.name)
                os.replace(file,target)
                replaced.append(target)
        except OSError:
            for target in reversed(replaced):
                original = backup/target.name
                if original.exists():
                    os.replace(original,target)
                else:
                    target.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=fm.FLIGHT)
    parser.add_argument("--craft",type=Path,default=fm.VEHICLE)
    parser.add_argument("--out",type=Path,default=fm.PROJECT/"Графики_отчёта")
    parser.add_argument("--step",type=float,default=.2)
    args = parser.parse_args()
    flight = fm.analyse(args.csv,args.craft,args.step)
    write_outputs(args.out, lambda target: report_figures(target,flight))
    print("Сохранено шесть графиков в",args.out)


if __name__ == "__main__":
    main()
