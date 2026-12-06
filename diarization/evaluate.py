"""Прогон оценки по test: per_meeting.csv, summary.csv, bootstrap.csv."""
import numpy as np
import pandas as pd

from .regions import get_regions  # noqa: F401  (для удобства импорта)
from .rttm import load_rttm, load_uem
from .scoring import score_meeting

REGIONS = ["single", "overlap", "nonspeech", "all"]
SEED = 42


def read_split(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def load_refs(root):
    """Все референсные RTTM и UEM из data/."""
    refs, uems = {}, {}
    import glob, os
    for p in glob.glob(f"{root}/data/ref_rttm/*.rttm"):
        refs.update(load_rttm(p))
    for p in glob.glob(f"{root}/data/uem/*.uem"):
        uems.update(load_uem(p))
    return refs, uems


def run_scoring(root, system, meetings, refs, uems):
    """Строки long-формата: system, meeting, region, секунды ошибок."""
    rows = []
    for mid in meetings:
        hyp = load_rttm(f"{root}/outputs/{system}/{mid}.rttm")
        assert list(hyp) == [mid], f"uri в {system}/{mid}.rttm = {list(hyp)}"
        s = score_meeting(refs[mid], hyp[mid], uems[mid])
        s["all"] = _all_region(refs[mid], hyp[mid], uems[mid])
        for region in REGIONS:
            d = s[region]
            rows.append({"system": system, "meeting": mid, "region": region,
                         "total_s": d["total"], "missed_s": d["missed"],
                         "fa_s": d["false_alarm"], "conf_s": d["confusion"]})
    return pd.DataFrame(rows)


def _all_region(ref, hyp, uem):
    from pyannote.metrics.identification import IdentificationErrorRate
    from .scoring import map_hypothesis
    mapped = map_hypothesis(ref, hyp, uem)
    d = IdentificationErrorRate(collar=0.0, skip_overlap=False)(
        ref, mapped, uem=uem, detailed=True)
    return {"missed": d["missed detection"], "false_alarm": d["false alarm"],
            "confusion": d["confusion"], "total": d["total"]}


def add_der(df):
    df = df.copy()
    err = df.missed_s + df.fa_s + df.conf_s
    df["der"] = np.where(df.total_s > 0, err / df.total_s.where(df.total_s > 0), np.nan)
    return df


def summarize(per_meeting):
    """Pooled (суммы секунд по всем митингам) -> проценты от total."""
    g = per_meeting.groupby(["system", "region"], sort=False)[
        ["total_s", "missed_s", "fa_s", "conf_s"]].sum().reset_index()
    ok = g.total_s > 0
    for c, n in [("missed_s", "missed_pct"), ("fa_s", "fa_pct"), ("conf_s", "conf_pct")]:
        g[n] = np.where(ok, 100 * g[c] / g.total_s.where(ok), np.nan)
    g["der_pct"] = g.missed_pct + g.fa_pct + g.conf_pct
    return g


def bootstrap_diff(per_meeting, region="overlap", a="vbx", b="pyannote",
                   n_iter=1000, seed=SEED):
    """Бутстрап по митингам: pooled DER(a) - DER(b) в регионе; 95% CI."""
    d = per_meeting[per_meeting.region == region].copy()
    d["err"] = d.missed_s + d.fa_s + d.conf_s
    piv_e = d.pivot(index="meeting", columns="system", values="err")
    piv_t = d.pivot(index="meeting", columns="system", values="total_s")
    meetings = piv_e.index.to_numpy()
    rng = np.random.default_rng(seed)

    def diff(idx):
        der = lambda s: piv_e.loc[idx, s].sum() / piv_t.loc[idx, s].sum()
        return 100 * (der(a) - der(b))

    point = diff(meetings)
    boots = np.array([diff(rng.choice(meetings, len(meetings), replace=True))
                      for _ in range(n_iter)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"region": region, "diff": f"{a} - {b}", "n_meetings": len(meetings),
            "n_iter": n_iter, "seed": seed, "diff_pp": point,
            "ci95_low": lo, "ci95_high": hi, "significant": bool(lo > 0 or hi < 0)}
