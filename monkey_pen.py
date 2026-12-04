# The mirrored-primitives pen, in plain Python. No libraries.
# Drawing n of seed 20261129 is always the same drawing.
#   python monkey_pen.py 922807 > monkey.svg

import math, sys

MASK = 2**64 - 1
GOLDEN = 0x9E3779B97F4A7C15

def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)

class Coin:
    """Every 'random' choice the pen makes comes from here."""
    def __init__(self, seed, n):
        self.state = mix(mix(seed) ^ ((n * GOLDEN) & MASK))
    def u(self):                                   # a number in [0, 1)
        self.state = (self.state + GOLDEN) & MASK
        return (mix(self.state) >> 11) / 2**53
    def int(self, lo, hi):                         # an integer in lo..hi
        return lo + min(hi - lo, int(self.u() * (hi - lo + 1)))

def draw(n, seed=20261129, C=128.0):
    coin = Coin(seed, n)
    shapes = []
    for _ in range(coin.int(1, 4)):                # 1 to 4 shapes
        kind = coin.int(0, 3)                      # line, circle, ellipse, arc
        r    = math.exp(math.log(6) + coin.u() * (math.log(48) - math.log(6)))
        u    = coin.u(); a = 0.3 + 0.7 * u if kind == 2 else 1.0   # ellipse squash
        rot  = coin.u() * 2 * math.pi
        a0   = coin.u() * 2 * math.pi
        u    = coin.u(); ext = math.radians(60 + 240 * u) if kind == 3 else 2 * math.pi
        cx   = r + coin.u() * (C - 2 * r)
        cy   = r + coin.u() * (C - 2 * r)
        shapes.append((kind, cx, cy, r, r * a, rot, a0, ext))
    mirrored = [(k, C - cx, cy, rx, ry, math.pi - rot, -a0, -ext)
                for (k, cx, cy, rx, ry, rot, a0, ext) in shapes]
    strokes = []
    for (k, cx, cy, rx, ry, rot, a0, ext) in shapes + mirrored:
        c, s = math.cos(rot), math.sin(rot)
        if k == 0:                                 # a straight line
            strokes.append([(cx - rx * c, cy - rx * s), (cx + rx * c, cy + rx * s)])
            continue
        m = max(9, math.ceil(abs(ext) * rx * (1 + ry / rx) / 2 / 2.0) + 1)
        pts = []
        for i in range(m):                         # walk along the ellipse
            t = a0 + ext * i / (m - 1)
            ex, ey = rx * math.cos(t), ry * math.sin(t)
            pts.append((min(max(cx + ex * c - ey * s, 0), C),
                        min(max(cy + ex * s + ey * c, 0), C)))
        strokes.append(pts)
    return strokes

def svg(strokes, C=128):
    paths = "".join('<polyline points="%s"/>' % " ".join("%.2f,%.2f" % p for p in st)
                    for st in strokes)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">'
            '<rect width="100%%" height="100%%" fill="white"/>'
            '<g fill="none" stroke="black" stroke-width="1.5" stroke-linecap="round" '
            'stroke-linejoin="round">%s</g></svg>' % (C, C, paths))

if __name__ == "__main__":
    print(svg(draw(int(sys.argv[1]) if len(sys.argv) > 1 else 922807)))
