"""Build the README figures in light and dark: python tools/make_figures.py (writes assets/readme/*.svg).
Numbers: tagger/analysis/retail.log (LR cheap+args), the replay summary (swap vs null), random = mean of 1/steps."""
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "assets" / "readme"
THEMES = {  # graphite + cobalt + ice blue
    "dark":  dict(bg="#14171C", edge="#2E343D", fg="#E6EAF0", mute="#9AA4B2", track="#20252D", line="#2B313A",
                  accent="#4C8DFF", pass_="#9FD8FF", fail="#6B7480", grey="#4A525E", ontext="#FFFFFF"),
    "light": dict(bg="#FFFFFF", edge="#D0D7DE", fg="#1C2128", mute="#57606A", track="#EEF2F6", line="#D8DEE4",
                  accent="#1F4FD8", pass_="#0B7FBF", fail="#8C959F", grey="#B6BEC7", ontext="#FFFFFF"),
}
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, monospace"

def frame(w, h, title, desc, body, t):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-labelledby="title desc"><title id="title">{title}</title><desc id="desc">{desc}</desc>'
            f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="24" fill="{t["bg"]}" stroke="{t["edge"]}" stroke-width="2"/>'
            f'<g font-family="{SANS}">{body}</g></svg>\n')

def hero(t):
    b = f'''<text x="64" y="88" fill="{t['mute']}" font-family="{MONO}" font-size="20" letter-spacing="2">AI AGENT QA</text>
<text x="60" y="172" fill="{t['fg']}" font-size="84" font-weight="800" letter-spacing="-2">Fork<tspan fill="{t['accent']}">Fault</tspan></text>
<text x="64" y="228" fill="{t['fg']}" font-size="30" font-weight="700">Finds the step that broke a failed AI agent run,</text>
<text x="64" y="268" fill="{t['fg']}" font-size="30" font-weight="700">first try in 3 of 4 runs.</text>
<text x="64" y="306" fill="{t['mute']}" font-size="26">Fix that step and replay: the run passes, 4 of 4 tested.</text>
<text x="64" y="360" fill="{t['mute']}" font-family="{MONO}" font-size="20">445 failed runs · no LLM call · runs on a CPU</text>
<g font-family="{MONO}">
<line x1="760" y1="150" x2="900" y2="150" stroke="{t['fg']}" stroke-width="4"/>
<line x1="900" y1="150" x2="1136" y2="150" stroke="{t['fail']}" stroke-width="4" stroke-dasharray="10 8"/>
<circle cx="776" cy="150" r="9" fill="{t['fg']}"/><circle cx="830" cy="150" r="9" fill="{t['fg']}"/><circle cx="884" cy="150" r="9" fill="{t['fg']}"/>
<circle cx="944" cy="150" r="15" fill="{t['bg']}" stroke="{t['accent']}" stroke-width="4"/><circle cx="944" cy="150" r="6" fill="{t['accent']}"/>
<circle cx="1004" cy="150" r="8" fill="{t['fail']}" opacity="0.6"/><circle cx="1060" cy="150" r="8" fill="{t['fail']}" opacity="0.6"/>
<text x="944" y="112" fill="{t['accent']}" font-size="20" text-anchor="middle">broken step</text>
<text x="1136" y="120" fill="{t['fail']}" font-size="22" font-weight="700" text-anchor="end">FAIL</text>
<path d="M 904 150 C 924 150, 924 262, 964 262 L 1136 262" fill="none" stroke="{t['pass_']}" stroke-width="4"/>
<circle cx="964" cy="262" r="11" fill="{t['pass_']}"/><circle cx="1024" cy="262" r="8" fill="{t['pass_']}"/><circle cx="1080" cy="262" r="8" fill="{t['pass_']}"/>
<text x="1136" y="238" fill="{t['pass_']}" font-size="22" font-weight="700" text-anchor="end">PASS</text>
<text x="1136" y="302" fill="{t['pass_']}" font-size="20" text-anchor="end">fixed, replayed</text>
</g>'''
    return frame(1200, 420, "ForkFault", "ForkFault finds the step that broke a failed AI agent run, first try in 3 of 4 runs. Fixing that step and replaying made the run pass in 4 of 4 tested runs.", b, t)

def scoreboard(t):
    W = 600; x0 = 340
    def row(y, label, sub, pct, txt, color, bold):
        w = W * pct
        return (f'<text x="64" y="{y+30}" fill="{t["fg"]}" font-size="24" font-weight="{700 if bold else 400}">{label}</text>'
                f'<text x="64" y="{y+58}" fill="{t["mute"]}" font-size="20">{sub}</text>'
                f'<rect x="{x0}" y="{y+8}" width="{W}" height="44" rx="8" fill="{t["track"]}"/>'
                f'<rect x="{x0}" y="{y+8}" width="{w:.0f}" height="44" rx="8" fill="{color}"/>'
                f'<text x="{x0 + w + 14:.0f}" y="{y+40}" fill="{t["fg"]}" font-size="26" font-weight="{800 if bold else 500}">{txt}</text>')
    b = (f'<text x="64" y="74" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">FINDING THE BROKEN STEP · 445 FAILED RUNS</text>'
         f'<text x="64" y="132" fill="{t["fg"]}" font-size="28" font-weight="700">Picked first try</text>'
         + row(150, "ForkFault", "", 0.764, "76%", t["accent"], True)
         + row(222, "Random step", "", 0.076, "8%", t["grey"], False)
         + f'<line x1="64" y1="314" x2="1136" y2="314" stroke="{t["line"]}" stroke-width="2"/>'
         + f'<text x="64" y="364" fill="{t["fg"]}" font-size="28" font-weight="700">Among its top 3 picks</text>'
         + row(382, "ForkFault", "", 0.975, "97.5%", t["accent"], True)
         + row(454, "Random 3 steps", "", 0.228, "23%", t["grey"], False)
         + f'<text x="64" y="572" fill="{t["mute"]}" font-size="20">Bar = share of failed runs where the broken step was found. A failed run has 13 agent steps (median).</text>')
    return frame(1200, 610, "Finding the broken step", "Across 445 failed runs, ForkFault picks the broken step first try in 76 percent of runs, against 8 percent for a random step. Among its top 3 picks it finds it in 97.5 percent, against 23 percent for 3 random steps.", b, t)

def replay(t):
    def runs(y, ok, label):
        s = f'<text x="64" y="{y+8}" fill="{t["fg"]}" font-size="24" font-weight="700">{label}</text>'
        for i in range(4):
            cx = 560 + i * 92; c = t["pass_"] if ok else t["fail"]
            s += f'<circle cx="{cx}" cy="{y}" r="32" fill="none" stroke="{c}" stroke-width="5"/>'
            s += (f'<path d="M {cx-14} {y} l 9 10 l 19 -22" fill="none" stroke="{c}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>' if ok else
                  f'<path d="M {cx-12} {y-12} l 24 24 m 0 -24 l -24 24" stroke="{c}" stroke-width="6" stroke-linecap="round"/>')
        s += f'<text x="930" y="{y+12}" fill="{c}" font-size="40" font-weight="800">{"4 of 4 pass" if ok else "0 of 4 pass"}</text>'
        return s
    b = (f'<text x="64" y="74" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">REPLAY FROM THE FLAGGED STEP · 4 FAILED RUNS</text>'
         + runs(150, True, "Correct action put in") + runs(260, False, "Run resumed unchanged"))
    return frame(1200, 330, "Replay from the flagged step", "In 4 failed runs, putting the correct action in at the step ForkFault flags made all 4 pass. Resuming the same runs unchanged passed none.", b, t)

def mistakes(t):
    segs = [(54, "Right action, wrong details", t["accent"], 1.0), (28, "Changed the wrong thing", t["accent"], 0.72), (18, "Wrong action", t["accent"], 0.5)]
    s, x, W = "", 64, 1072
    for p, lab, c, op in segs:
        w = W * p / 100
        s += f'<rect x="{x:.0f}" y="100" width="{w-6:.0f}" height="64" rx="8" fill="{c}" opacity="{op}"/>'
        s += f'<text x="{x+18:.0f}" y="144" fill="{t["ontext"]}" font-size="32" font-weight="800">{p}%</text>'
        s += f'<text x="{x:.0f}" y="204" fill="{t["fg"]}" font-size="22">{lab}</text>'
        x += w
    b = (f'<text x="64" y="74" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">WHEN THE BROKEN STEP WAS A WRONG ACTION</text>' + s
         + f'<text x="64" y="268" fill="{t["fg"]}" font-size="24">Riskiest action: <tspan font-weight="700" fill="{t["accent"]}">cancel order</tspan>, the broken step in 80 of 121 cancels in failed runs</text>')
    return frame(1200, 310, "What the broken step did", "Of the broken steps that were wrong actions: 54 percent were the right action with wrong details, 28 percent changed something they should not, 18 percent were the wrong action. Cancel order was the broken step in 80 of 121 cancel calls in failed runs.", b, t)

def loop(t):
    nodes = [("Fork", "restore the run", "at any step"), ("Flag", "rank the steps", "with 22 checks"), ("Prove", "fix the step,", "replay, re-grade"),
             ("Learn", "learn from flags,", "then need no key"), ("Triage", "can a retry", "recover the run?")]
    bw, gap, s = 198, 20.5, ""
    for i, (n, a, c) in enumerate(nodes):
        x = 64 + i * (bw + gap); hot = n in ("Flag", "Prove")
        s += f'<rect x="{x:.0f}" y="96" width="{bw}" height="140" rx="14" fill="{t["track"]}" stroke="{t["accent"] if hot else t["edge"]}" stroke-width="2"/>'
        s += f'<text x="{x+18:.0f}" y="142" fill="{t["fg"]}" font-size="30" font-weight="700">{n}</text>'
        s += f'<text x="{x+18:.0f}" y="182" fill="{t["mute"]}" font-size="20">{a}</text><text x="{x+18:.0f}" y="208" fill="{t["mute"]}" font-size="20">{c}</text>'
    b = (f'<text x="64" y="70" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">THE LOOP</text>' + s
         + f'<text x="64" y="280" fill="{t["mute"]}" font-size="20">Learns from 22 numbers per step, so the history it keeps is numbers, not conversations.</text>')
    return frame(1200, 316, "How ForkFault works", "Five stages: fork a failed run at any step, flag the broken step, prove it by fixing that step and replaying, learn from the flags so new runs need no answer key, and triage by whether a retry can recover the run. Learning uses 22 numbers per step.", b, t)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("hero", hero), ("scoreboard", scoreboard), ("replay", replay), ("mistakes", mistakes), ("loop", loop)]:
        for theme, t in THEMES.items():
            (OUT / f"{name}-{theme}.svg").write_text(fn(t), encoding="utf-8")
    print(sorted(p.name for p in OUT.glob("*.svg")))
