# The rorschach_lift pen, in plain Python. No libraries.
# A pen whose turning rate drifts at random, that sometimes lifts, folded in half like an inkblot.
# Drawing n of seed 20261129 is always the same drawing.
#   python rorschach_pen.py 40098035 | Out-File -Encoding utf8 rorschach.svg

import math, sys

MASK = 2**64 - 1
GOLDEN = 0x9E3779B97F4A7C15
B = 0x5DEECE66D                                    # offset for the motion stream's seed

def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)

class Coin:
    def __init__(self, seed, n):
        self.state = mix(mix(seed) ^ ((n * GOLDEN) & MASK))
    def u(self):
        self.state = (self.state + GOLDEN) & MASK
        return (mix(self.state) >> 11) / 2**53
    def wobble(self):
        u1, u2 = self.u(), self.u()
        return math.sqrt(-2 * math.log(1 - u1)) * math.cos(2 * math.pi * u2)

def draw(n, seed=20261129, C=128.0, step=3.0, sigma=math.radians(4), decay=0.97, p_lift=0.01):
    plan = Coin(seed, n)
    steps = 50 + min(350, int(plan.u() * 351))     # 50 to 400 steps
    coin = Coin(seed + B, n)
    x, y = coin.u() * C, coin.u() * C
    th, w = coin.u() * 2 * math.pi, 0.0
    inside = lambda x, y: 0 <= x <= C and 0 <= y <= C
    strokes = [[(x, y)]]
    for t in range(steps):
        if coin.u() < p_lift:                      # lift the pen, land anywhere
            x, y = coin.u() * C, coin.u() * C
            th, w = coin.u() * 2 * math.pi, 0.0
            strokes.append([(x, y)])
            continue
        w2 = decay * w + sigma * coin.wobble()     # the turn rate drifts
        h = th + w2
        nx, ny = x + step * math.cos(h), y + step * math.sin(h)
        tries = 0
        while not inside(nx, ny) and tries < 1000:
            if tries < 16:
                w2 = decay * w + sigma * coin.wobble(); h = th + w2
            else:
                h = coin.u() * 2 * math.pi; w2 = 0.0
            nx, ny = x + step * math.cos(h), y + step * math.sin(h)
            tries += 1
        th, w = h, w2
        x, y = min(max(nx, 0), C), min(max(ny, 0), C)
        strokes[-1].append((x, y))
    return strokes + [[(C - x, y) for x, y in s] for s in strokes]   # fold: the mirror image

def svg(strokes, C=128):
    lines = "".join('<polyline points="%s"/>' % " ".join("%.2f,%.2f" % p for p in s)
                    for s in strokes if len(s) > 1)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">'
            '<rect width="100%%" height="100%%" fill="white"/>'
            '<g fill="none" stroke="black" stroke-width="1" stroke-linecap="round" stroke-linejoin="round">'
            '%s</g></svg>' % (C, C, lines))

if __name__ == "__main__":
    print(svg(draw(int(sys.argv[1]) if len(sys.argv) > 1 else 40098035)))
