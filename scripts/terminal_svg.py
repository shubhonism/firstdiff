"""Draw terminal output as an SVG for the README.

python scripts/terminal_svg.py "$ command" < output-with-colours.txt > docs/demo.svg
"""

import html
import re
import sys

COLORS = {"31": "#ff7b72", "32": "#7ee787", "33": "#e3b341", "2": "#8b949e", "1": "#ffffff"}
CHAR, LINE, PAD, TOP = 8.4, 21, 20, 46


def spans(text):
    color, out = None, []
    for piece in re.split(r"(\x1b\[\d+m)", text):
        code = re.fullmatch(r"\x1b\[(\d+)m", piece)
        if code:
            color = COLORS.get(code[1])
        elif piece:
            weight = ' font-weight="bold"' if color == "#ffffff" else ""
            fill = f' fill="{color}"' if color else ""
            out.append(f"<tspan{fill}{weight}>{html.escape(piece)}</tspan>")
    return "".join(out)


lines = ["\x1b[1m" + sys.argv[1] + "\x1b[0m", "", *sys.stdin.read().rstrip().split("\n")]
plain = [re.sub(r"\x1b\[\d+m", "", line) for line in lines]
width = int(max(map(len, plain)) * CHAR + 2 * PAD)
height = TOP + LINE * len(lines) + PAD // 2
label = html.escape(" ".join(p.strip() for p in plain if p.strip()), quote=True)
print(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
    f'width="{width}" height="{height}" role="img" aria-label="{label}">\n'
    f'<rect width="{width}" height="{height}" rx="10" fill="#0d1117"/>'
)
for n, color in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
    print(f'<circle cx="{PAD + 4 + 20 * n}" cy="20" r="6" fill="{color}"/>')
print(
    '<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" '
    'font-size="14" fill="#c9d1d9" xml:space="preserve">'
)
for n, line in enumerate(lines):
    print(f'<text x="{PAD}" y="{TOP + LINE * n + 8}">{spans(line)}</text>')
print("</g>\n</svg>")
