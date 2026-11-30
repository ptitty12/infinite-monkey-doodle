"""Named generator configurations. `baseline` is the pre-registered first experiment;
variants are kept separate and never mixed into baseline results."""
from .pens_multi import CurlWalkConfig, LiftWalkConfig, PrimitivesConfig, StrokesConfig
from .walks import WalkConfig

CONFIGS = {
    # The brief's baseline: 128x128 square, uniform random start, 20-500 steps,
    # 8 equally likely directions, fixed step length, resample-at-boundary.
    "baseline": WalkConfig(name="baseline"),
    # Variants (exploratory; each changes one idea relative to baseline)
    "short": WalkConfig(name="short", min_steps=5, max_steps=60),
    "persistent": WalkConfig(name="persistent", p_keep=0.8),
    "smooth": WalkConfig(name="smooth", mode="smooth", step_len=3.0, turn_std_deg=25.0),
    # Multi-stroke pens, fixed in PENS.md before any of them was run.
    "lift": LiftWalkConfig(name="lift"),
    "strokes_smooth": StrokesConfig(name="strokes_smooth", style="smooth", min_len=8, max_len=60),
    "strokes_straight": StrokesConfig(name="strokes_straight", style="straight", min_len=2, max_len=5),
    "primitives": PrimitivesConfig(name="primitives"),
    "primitives_mirror": PrimitivesConfig(name="primitives_mirror", min_strokes=1, max_strokes=4, mirror=True),
    # Pure random-walk pens with drifting curvature (no shapes), fixed in PENS.md before any was scored.
    "curl": CurlWalkConfig(name="curl"),
    "curl_lift": CurlWalkConfig(name="curl_lift", p_lift=0.01),
    "rorschach": CurlWalkConfig(name="rorschach", min_steps=30, max_steps=250, mirror=True),
    "rorschach_lift": CurlWalkConfig(name="rorschach_lift", p_lift=0.01, mirror=True),
    # Curl walks whose pen lifts restart on a point already drawn (branches), fixed in PENS.md before any was scored.
    "sprout": CurlWalkConfig(name="sprout", p_lift=0.02, sprout=True),
    "sprout_mirror": CurlWalkConfig(name="sprout_mirror", p_lift=0.02, sprout=True, mirror=True),
}
SHAPE_PENS = {"primitives", "primitives_mirror"}  # place geometric shapes; set aside as too close to drawing
PENS = CONFIGS  # every selectable pen, by name

# Quick, Draw! classes that are pure geometric shapes or pen marks. A random line
# trivially *is* one of these, so we report winners with and without them.
ABSTRACT = {"circle", "square", "triangle", "hexagon", "octagon", "line", "squiggle", "zigzag"}
