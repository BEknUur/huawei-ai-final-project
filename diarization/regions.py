# Делит встречу на регионы: один спикер, несколько спикеров, тишина.
def get_regions(ref, uem):
    """Timelines of single (1 speaker), overlap (>=2) and nonspeech regions inside the UEM."""
    # Регионы строим только по эталону: ошибки системы не должны менять границы оценки.
    # Длительность overlap здесь — обычное время, а не сумма времени всех говорящих.
    ref = ref.support()  # склеиваем соседние сегменты одного спикера
    speech = ref.get_timeline().support()  # всё время, где хоть кто-то говорит
    overlap = ref.get_overlap()  # участки, где говорят двое и больше
    # extrude вычитает интервалы одной временной шкалы из другой.
    single = speech.extrude(overlap)  # речь минус перекрытия = один спикер
    nonspeech = uem.extrude(speech)  # оцениваемое время минус речь = тишина
    # обрезаем все регионы по границам UEM
    # mode="intersection" оставляет только пересечение с UEM, в том числе обрезанные края сегментов.
    return {
        "single": single.crop(uem, mode="intersection"),
        "overlap": overlap.crop(uem, mode="intersection"),
        "nonspeech": nonspeech.crop(uem, mode="intersection"),
    }
