"""Statistics by meetings
How to run: PYTHONPATH=. python scripts/data_stats.py  ->  results/data_stats.csv
"""
# Статистика по встречам: длительность, речь, перекрытия, число спикеров.
# Запуск: PYTHONPATH=. python scripts/data_stats.py  ->  results/data_stats.csv

import csv
from pathlib import Path

from diarization import get_regions, load_rttm, load_uem

DATA = Path("data")  # папка с данными
# колонки итоговой таблицы
# Порядок полей задаёт столбцы CSV; _h — часы, _pct — проценты.
COLUMNS = [
    "split",
    "meeting",
    "duration_h",
    "speech_h",
    "single_h",
    "overlap_h",
    "overlap_pct",
    "n_speakers",
]


# Считает длительности регионов (в секундах) и спикеров для одной встречи.
def meeting_stats(meeting):
    ref = load_rttm(DATA / "ref_rttm" / f"{meeting}.rttm")[meeting]  # эталонная разметка
    uem = load_uem(DATA / "uem" / f"{meeting}.uem")[meeting]  # оцениваемые участки
    regions = get_regions(ref, uem)

    # Здесь считаем календарное время: два голоса одновременно дают одну секунду overlap.
    # В знаменателе DER такая секунда даёт две спикер-секунды — это другая величина.
    duration = uem.duration()  # общая оцениваемая длительность
    single = regions["single"].duration()  # говорит один
    overlap = regions["overlap"].duration()  # говорят несколько
    nonspeech = regions["nonspeech"].duration()  # тишина
    # проверка: регионы должны покрывать всё время без пропусков и наложений
    assert abs(single + overlap + nonspeech - duration) < 1e-3, meeting

    # Возвращаем исходные секунды без округления, чтобы суммарная статистика не теряла точность.
    return {
        "meeting": meeting,
        "duration": duration,
        "single": single,
        "overlap": overlap,
        "speakers": set(ref.labels()),  # множество спикеров встречи
    }


# Собирает строку таблицы: секунды -> часы, доля перекрытий в процентах.
def make_row(split, name, duration, single, overlap, speakers):
    # Доля overlap считается от времени речи, поэтому тишина не уменьшает этот процент.
    speech = single + overlap  # всё время речи
    # Округление выполняется только для представления результатов в CSV.
    return {
        "split": split,
        "meeting": name,
        "duration_h": round(duration / 3600, 3),
        "speech_h": round(speech / 3600, 3),
        "single_h": round(single / 3600, 3),
        "overlap_h": round(overlap / 3600, 3),
        "overlap_pct": round(100 * overlap / speech, 1),  # % перекрытий от речи
        "n_speakers": len(speakers),
    }


# Проходит по dev и test, считает статистику и пишет CSV.
def main():
    rows = []
    for split in ["dev", "test"]:
        # список встреч сплита
        meetings = (DATA / "splits" / f"{split}.txt").read_text().split()
        # Сначала считаем каждую встречу; эти же значения используются для строки TOTAL.
        stats = [meeting_stats(m) for m in meetings]

        # строка на каждую встречу
        for s in stats:
            row = make_row(
                split,
                s["meeting"],
                s["duration"],
                s["single"],
                s["overlap"],
                s["speakers"],
            )
            # предупреждаем о подозрительной доле перекрытий
            if not 1 <= row["overlap_pct"] <= 50:
                print(f"WARNING {s['meeting']}: overlap {row['overlap_pct']}%")
            rows.append(row)

        # итоговая строка по всему сплиту
        # Итоговый процент вычисляется из суммарных длительностей, а не средним по встречам.
        rows.append(
            make_row(
                split,
                "TOTAL",
                sum(s["duration"] for s in stats),
                sum(s["single"] for s in stats),
                sum(s["overlap"] for s in stats),
                set().union(*(s["speakers"] for s in stats)),  # уникальные спикеры сплита
            )
        )

    # сохраняем таблицу в results/
    Path("results").mkdir(exist_ok=True)
    with open("results/data_stats.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        # Первая строка — названия столбцов; далее идут встречи и итоги по выборкам.
        writer.writeheader()
        writer.writerows(rows)


# точка входа при запуске как скрипта
if __name__ == "__main__":
    main()
