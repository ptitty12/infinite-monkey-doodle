# The smooth pen, in plain Python. No libraries.
# One unbroken line: the pen walks forward, turning a little at random each step.
# Drawing n of seed 20261129 is always the same drawing.
#   python scribble_pen.py 731042 | Out-File -Encoding utf8 scribble.svg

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
    def wobble(self):                              # a bell-curve number (mean 0, spread 1)
        u1, u2 = self.u(), self.u()
        return math.sqrt(-2 * math.log(1 - u1)) * math.cos(2 * math.pi * u2)

def draw(n, seed=20261129, C=128.0, step=3.0, turn=math.radians(25)):
    coin = Coin(seed, n)
    steps = 20 + min(480, int(coin.u() * 481))    # 20 to 500 steps
    x, y = coin.u() * C, coin.u() * C              # start anywhere in the square
    heading = coin.u() * 2 * math.pi               # facing any way
    inside = lambda x, y: 0 <= x <= C and 0 <= y <= C
    line = [(x, y)]
    for t in range(steps):
        if t > 0:
            heading += turn * coin.wobble()        # turn a little, at random
        nx, ny = x + step * math.cos(heading), y + step * math.sin(heading)
        tries = 0
        while not inside(nx, ny) and tries < 1000: # about to leave the square: pick another turn
            if tries < 16:
                h = heading + turn * coin.wobble()
            else:
                h = coin.u() * 2 * math.pi; coin.u()
            nx, ny = x + step * math.cos(h), y + step * math.sin(h)
            if inside(nx, ny):
                heading = h
            tries += 1
        x, y = min(max(nx, 0), C), min(max(ny, 0), C)
        line.append((x, y))
    return line

def svg(line, C=128):
    pts = " ".join("%.2f,%.2f" % p for p in line)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">'
            '<rect width="100%%" height="100%%" fill="white"/>'
            '<polyline points="%s" fill="none" stroke="black" stroke-width="1"'
            ' stroke-linecap="round" stroke-linejoin="round"/></svg>' % (C, C, pts))

if __name__ == "__main__":
    print(svg(draw(int(sys.argv[1]) if len(sys.argv) > 1 else 731042)))
