"""Fetch and parse Google Quick, Draw! simplified strokes (binary format).

Data: https://github.com/googlecreativelab/quickdraw-dataset (CC BY 4.0).
We fetch only the first BYTES_PER_CLASS bytes of each category's .bin file with
an HTTP Range request and parse the complete records inside it.

Binary record layout (little endian), from the dataset README:
    key_id u64 | countrycode 2s | recognized i8 | timestamp u32 | n_strokes u16
    per stroke: n_points u16 | x u8[n_points] | y u8[n_points]
"""
from __future__ import annotations

import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)
BIN_URL = "https://storage.googleapis.com/quickdraw_dataset/full/binary/{}.bin"
BYTES_PER_CLASS = 4_000_000


def fetch_categories(cache: Path) -> list[str]:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CATEGORIES_URL, timeout=60) as r:
            cache.write_bytes(r.read())
    return [c.strip() for c in cache.read_text().splitlines() if c.strip()]


def fetch_bin_prefix(category: str, out: Path, nbytes: int = BYTES_PER_CLASS) -> Path:
    if out.exists() and out.stat().st_size > 0:
        return out
    url = BIN_URL.format(urllib.request.quote(category))
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(out)
            return out
        except Exception:  # noqa: BLE001 - retry transient network errors
            if attempt == 4:
                raise
    return out


def fetch_all(categories: list[str], dest: Path, workers: int = 16) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda c: fetch_bin_prefix(c, dest / f"{c}.bin"), categories))


def _scan(buf):
    """Numba pass 1: count complete drawings and points in the prefix."""
    n = buf.shape[0]
    pos = 0
    D = 0
    P = 0
    while pos + 17 <= n:
        ns = buf[pos + 15] | (buf[pos + 16] << 8)
        p = pos + 17
        pts = 0
        ok = True
        for _ in range(ns):
            if p + 2 > n:
                ok = False
                break
            npt = buf[p] | (buf[p + 1] << 8)
            p += 2
            if p + 2 * npt > n:
                ok = False
                break
            pts += npt
            p += 2 * npt
        if not ok:
            break
        D += 1
        P += pts
        pos = p
    return D, P


def _fill(buf, D, P):
    pts = np.empty((P, 2), np.uint8)
    newstroke = np.zeros(P, np.bool_)
    offsets = np.zeros(D + 1, np.int64)
    recognized = np.zeros(D, np.bool_)
    key_id = np.zeros(D, np.uint64)
    country = np.zeros((D, 2), np.uint8)
    pos = 0
    k = 0
    for d in range(D):
        kid = np.uint64(0)
        for b in range(8):
            kid |= np.uint64(buf[pos + b]) << np.uint64(8 * b)
        key_id[d] = kid
        country[d, 0] = buf[pos + 8]
        country[d, 1] = buf[pos + 9]
        recognized[d] = buf[pos + 10] == 1
        ns = buf[pos + 15] | (buf[pos + 16] << 8)
        p = pos + 17
        for _ in range(ns):
            npt = buf[p] | (buf[p + 1] << 8)
            p += 2
            for i in range(npt):
                pts[k + i, 0] = buf[p + i]
                pts[k + i, 1] = buf[p + npt + i]
            if npt > 0:
                newstroke[k] = True
            k += npt
            p += 2 * npt
        offsets[d + 1] = k
        pos = p
    return pts, newstroke, offsets, recognized, key_id, country


try:
    from numba import njit

    _scan = njit(cache=True)(_scan)
    _fill = njit(cache=True)(_fill)
except ImportError:  # pure-python fallback (slow)
    pass


def parse_bin(raw: bytes):
    buf = np.frombuffer(raw, np.uint8).astype(np.int64)
    D, P = _scan(buf)
    pts, newstroke, offsets, recognized, key_id, country = _fill(buf, D, P)
    return {
        "pts": pts, "newstroke": newstroke, "offsets": offsets, "recognized": recognized,
        "key_id": key_id, "country": np.array([bytes(c).decode("ascii", "replace") for c in country]),
    }


def parse_bin_py(raw: bytes):
    """Reference pure-Python parser (used by the smoke test to check the fast one).

    Returns dict of flat arrays:
        pts      uint8 [P, 2]   all points of all strokes
        newstroke bool [P]      True where a point starts a new stroke (pen-up before it)
        offsets  int64 [D+1]    point offsets per drawing
        recognized bool [D], key_id uint64 [D], country <U2 [D]
    """
    pos, n = 0, len(raw)
    xs, ys, new, offsets = [], [], [], [0]
    recog, keys, ctry = [], [], []
    total = 0
    while True:
        if pos + 17 > n:
            break
        key_id, cc, rec, _ts, n_strokes = struct.unpack_from("<Q2sbIH", raw, pos)
        p = pos + 17
        dx, dy, dn = [], [], []
        ok = True
        for _ in range(n_strokes):
            if p + 2 > n:
                ok = False
                break
            (npt,) = struct.unpack_from("<H", raw, p)
            p += 2
            if p + 2 * npt > n:
                ok = False
                break
            dx.append(np.frombuffer(raw, np.uint8, npt, p))
            dy.append(np.frombuffer(raw, np.uint8, npt, p + npt))
            flags = np.zeros(npt, bool)
            if npt:
                flags[0] = True
            dn.append(flags)
            p += 2 * npt
        if not ok:
            break
        pos = p
        if dx:
            xs.extend(dx)
            ys.extend(dy)
            new.extend(dn)
            total += sum(len(a) for a in dx)
        offsets.append(total)
        recog.append(rec == 1)
        keys.append(key_id)
        ctry.append(cc.decode("ascii", "replace"))
    pts = np.stack([np.concatenate(xs), np.concatenate(ys)], 1) if xs else np.zeros((0, 2), np.uint8)
    return {
        "pts": pts,
        "newstroke": np.concatenate(new) if new else np.zeros(0, bool),
        "offsets": np.asarray(offsets, np.int64),
        "recognized": np.asarray(recog, bool),
        "key_id": np.asarray(keys, np.uint64),
        "country": np.asarray(ctry),
    }
