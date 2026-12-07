"""Hand-written seeds. Prompts here are training text and must stay clear of
training/holdout.py. The flywheel checks that."""

SEEDS = [
    {
        "id": "rect",
        "path": "guest/rect.s",
        "kind": "rect",
        "prompts": [
            "draw an 80 by 24 amber rectangle at 40,40 and stop",
            "Fill an amber 80 by 24 rectangle whose corner is 40,40. Then halt.",
        ],
        "spec": {"color": 0xF0A202, "x": 40, "y": 40, "w": 80, "h": 24},
    },
    {
        "id": "rect_blue",
        "path": "training/seeds/rect_blue.s",
        "kind": "rect",
        "prompts": [
            "Draw a 64 by 32 block of color 0x2060E0 at x=16, y=24 and stop.",
        ],
        "spec": {"color": 0x2060E0, "x": 16, "y": 24, "w": 64, "h": 32},
    },
    {
        "id": "two_blocks",
        "path": "training/seeds/two_blocks.s",
        "kind": "rect",
        "prompts": [
            "Draw a 48 by 20 red block at 20,30 and a 36 by 36 teal block at 90,70, then stop.",
        ],
        "spec": {"color": 0xC04040, "x": 20, "y": 30, "w": 48, "h": 20},
    },
    {
        "id": "walker",
        "path": "training/seeds/walker.s",
        "kind": "loop",
        "curriculum": True,
        "copies": 4,
        "weight": 4,
        "prompts": [
            "A 40 by 28 block of color 0xE07020 walks right across a 0x181410 field and wraps before x=900.",
        ],
        "spec": {},
    },
    {
        "id": "column",
        "path": "training/seeds/column.s",
        "kind": "rect",
        "prompts": [
            "Draw a vertical line of color 0x44AAFF at x=160 from top to bottom, then stop.",
        ],
        "spec": {"color": 0x44AAFF, "x": 160, "y": 0, "w": 1, "h": 768},
    },
    {
        "id": "spark",
        "path": "training/seeds/spark.s",
        "kind": "halt",
        "prompts": [
            "Plot 40 white pixels at random positions inside 512 by 256, then stop.",
        ],
        "spec": {},
    },
    {
        "id": "tap",
        "path": "training/seeds/tap.s",
        "kind": "loop",
        "curriculum": True,
        "copies": 4,
        "weight": 4,
        "prompts": [
            "Near bat answers w and s, q quits. Ball 0xE07020 crosses field 0x181410, the bat is 0x40A0C0, and a 0xC0A030 mark is drawn once the ball meets a side.",
        ],
        "spec": {
            "ball": 0xE07020, "paddle": 0x40A0C0, "score": 0xC0A030,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "swing",
        "path": "training/seeds/swing.s",
        "kind": "loop",
        "curriculum": True,
        "copies": 4,
        "weight": 4,
        "prompts": [
            "Near bat answers w and s, q quits. Ball 0x8040C0 starts right of center on field 0x101218, the bat is 0x20C0A0, and a white mark is drawn once the ball meets a side.",
        ],
        "spec": {
            "ball": 0x8040C0, "paddle": 0x20C0A0, "score": 0xFFFFFF,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "pong",
        "path": "guest/pong.s",
        "kind": "loop",
        "long": True,
        "loss": False,
        "curriculum": True,
        "copies": 1,
        "prompts": [
            "Left paddle answers w and s, the right paddle follows the ball, q quits. Ball 0xF0A202, paddles 0x7DCEA0, score pips 0xE6E1D4, background 0x101218.",
            "Write the paddle game: w up, s down, q leaves, the right side tracks the ball.",
        ],
        "spec": {
            "ball": 0xF0A202, "paddle": 0x7DCEA0, "score": 0xE6E1D4,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "hopper",
        "path": "training/seeds/hopper.s",
        "kind": "halt",
        "curriculum": True,
        "copies": 4,
        "weight": 4,
        "prompts": [
            "A 24 by 20 square of color 0xC060D0 falls under gravity, c sets its vertical speed upward, a 0x3A7A3A bar approaches from the right, and a collision with that bar or the bottom edge ends the program.",
        ],
        "spec": {"bird": 0xC060D0, "key": "c"},
    },
    {
        "id": "bounce",
        "path": "training/seeds/bounce.s",
        "kind": "loop",
        "curriculum": True,
        "copies": 4,
        "weight": 4,
        "prompts": [
            "A 16 by 16 block of color 0x44AAFF moves across a 0x181410 field and reverses direction at each screen edge.",
        ],
        "spec": {},
    },
    {
        "id": "rally",
        "path": "training/seeds/rally.s",
        "kind": "loop",
        "long": True,
        "loss": False,
        "curriculum": True,
        "copies": 1,
        "prompts": [
            "Left paddle answers w and s, the far paddle follows the ball, q quits. Ball 0xF0A202, paddles 0x7DCEA0, score square 0xE6E1D4, field 0x101218.",
            "Paddle rally on keys w, s, and q. The far side tracks the ball. Colors 0xF0A202, 0x7DCEA0, 0xE6E1D4, and 0x101218.",
        ],
        "spec": {
            "ball": 0xF0A202, "paddle": 0x7DCEA0, "score": 0xE6E1D4,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "volley",
        "path": "training/seeds/volley.s",
        "kind": "loop",
        "long": True,
        "loss": False,
        "curriculum": True,
        "copies": 1,
        "prompts": [
            "Short volley. The near bat answers w and s, the other bat follows the ball, q quits. Ball 0xF0A202, bats 0x7DCEA0, tally 0xE6E1D4, field 0x101218.",
            "A short paddle game on w, s, and q. The other bat chases the ball. A tally appears after the ball leaves a side. Colors 0xF0A202, 0x7DCEA0, 0xE6E1D4, and 0x101218.",
        ],
        "spec": {
            "ball": 0xF0A202, "paddle": 0x7DCEA0, "score": 0xE6E1D4,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "lifter",
        "path": "training/seeds/lifter.s",
        "kind": "halt",
        "curriculum": True,
        "copies": 2,
        "prompts": [
            "A 20 by 20 block of color 0xC0A030 falls, c sets its upward speed, a 0x2060E0 column approaches from the right, and hitting the column or falling off the bottom stops the program.",
        ],
        "spec": {"bird": 0xC0A030, "key": "c"},
    },
    {
        "id": "slide",
        "path": "training/seeds/slide.s",
        "kind": "loop",
        "curriculum": True,
        "copies": 1,
        "weight": 4,
        "prompts": [
            "The left bat moves up on w and down on s. q leaves. Ball 0xF0A202 travels on a diagonal over field 0x101218, the bat is 0x7DCEA0, and a 0xE6E1D4 mark is drawn when the ball reaches the left side.",
            "Diagonal ball, left bat, q quits. w raises the bat and s lowers it. Colors 0xF0A202, 0x7DCEA0, 0xE6E1D4, and field 0x101218.",
        ],
        "spec": {
            "ball": 0xF0A202, "paddle": 0x7DCEA0, "score": 0xE6E1D4,
            "up": "w", "down": "s", "quit": "q",
        },
    },
    {
        "id": "drop",
        "path": "training/seeds/drop.s",
        "kind": "halt",
        "curriculum": True,
        "copies": 1,
        "weight": 4,
        "prompts": [
            "An 18 by 18 square of color 0x8040C0 falls. b sets its upward speed. A column of color 0x20C0A0 approaches from the right. Touching that column or the bottom edge stops the program.",
            "Square 0x8040C0 drops until b lifts it. Column 0x20C0A0 comes from the right. A collision or the bottom edge halts.",
        ],
        "spec": {"bird": 0x8040C0, "key": "b"},
    },
]

# Colors the mutator may write. Held-out colors are not in this list.
PALETTE = [
    0x2060E0, 0xC04040, 0x40A0C0, 0xE07020, 0xF0A202, 0x7DCEA0,
    0xE6E1D4, 0x44AAFF, 0xFFFFFF, 0xC0A030, 0x8040C0, 0x20C0A0,
    0x181410, 0x101218, 0x3A7A3A,
]

# Key triples (up, down, quit) that are not the held-out i/k/x rally.
KEYSETS = [("a", "z", "o"), ("e", "d", "p"), ("j", "l", "u"), ("f", "v", "b"), ("h", "n", "m")]
