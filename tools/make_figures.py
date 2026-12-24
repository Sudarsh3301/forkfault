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

def base_hero(t):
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

def hero(t):
    s = base_hero(t)
    s = s.replace(">AI AGENT QA<", ">AI AGENT QA · COUNTERFACTUAL REPLAY<")
    s = s.replace("Finds the step that broke a failed AI agent run,", "A QA loop for AI agents.")
    s = s.replace('font-size="30" font-weight="700">first try in 3 of 4 runs.', 'font-size="28" font-weight="400">Fork the failed run, find the broken step,')
    s = s.replace(f'fill="{t["mute"]}" font-size="26">Fix that step and replay: the run passes, 4 of 4 tested.', f'fill="{t["fg"]}" font-size="28" font-weight="400">prove the fix by replaying it.')
    return s

def loopproof(t):
    cards = [("Fork", "8/8", "resumes of passed", "runs still pass", False),
             ("Flag", "76%", "first try; rule 70%,", "random 8%", False),
             ("Prove", "4/4", "pass once the step", "is fixed (0/4 as is)", False),
             ("Learn", "2 of 3", "new agents where it", "beats the rule", True),
             ("Triage", "6/8", "failures 8 retries", "did not recover", True)]
    bw, gap, s = 198, 20.5, ""
    for i, (n, big, a, b, early) in enumerate(cards):
        x = 64 + i * (bw + gap); hot = n in ("Flag", "Prove")
        dash = ' stroke-dasharray="8 6"' if early else ""
        s += f'<rect x="{x:.0f}" y="92" width="{bw}" height="270" rx="16" fill="{t["track"]}" stroke="{t["accent"] if hot else t["edge"]}" stroke-width="{3 if hot else 2}"{dash}/>'
        s += f'<text x="{x+20:.0f}" y="128" fill="{t["mute"]}" font-family="{MONO}" font-size="18">0{i+1}</text>'
        if early:
            s += f'<text x="{x+bw-18:.0f}" y="128" fill="{t["mute"]}" font-family="{MONO}" font-size="16" text-anchor="end">EARLY</text>'
        s += f'<text x="{x+20:.0f}" y="166" fill="{t["fg"]}" font-size="30" font-weight="700">{n}</text>'
        s += f'<text x="{x+20:.0f}" y="246" fill="{t["accent"] if hot else t["fg"]}" font-size="54" font-weight="800">{big}</text>'
        s += f'<text x="{x+20:.0f}" y="296" fill="{t["mute"]}" font-size="19">{a}</text><text x="{x+20:.0f}" y="322" fill="{t["mute"]}" font-size="19">{b}</text>'
        if i < 4:
            ax = x + bw + 3
            s += f'<path d="M {ax:.0f} 227 l 13 0 m -5 -5 l 5 5 l -5 5" fill="none" stroke="{t["mute"]}" stroke-width="2"/>'
    body = (f'<text x="64" y="64" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">THE LOOP, MEASURED</text>' + s
            + f'<text x="64" y="404" fill="{t["mute"]}" font-size="20">Flag: 445 failed runs from 4 commercial agents and ours · Fork, Prove, Triage: our Qwen3-4B test agent</text>')
    return frame(1200, 440, "The ForkFault loop",
                 "Fork: 8 of 8 resumes of passed runs still pass. Flag: the broken step is found first try in 76 percent of 445 failed runs, against 70 percent for a simple rule and 8 percent at random. Prove: 4 of 4 runs pass once the step is fixed, 0 of 4 resumed as is. Learn, early: trained on one agent, it beats the rule on 2 of 3 new agents. Triage, early: in 6 of 8 failures, 8 retries did not recover the run.", body, t)

def scoreboard(t):
    W, x0 = 560, 380
    def row(y, label, pct, txt, color, bold):
        w = W * pct
        return (f'<text x="64" y="{y+38}" fill="{t["fg"]}" font-size="24" font-weight="{700 if bold else 400}">{label}</text>'
                f'<rect x="{x0}" y="{y+8}" width="{W}" height="40" rx="8" fill="{t["track"]}"/>'
                f'<rect x="{x0}" y="{y+8}" width="{w:.0f}" height="40" rx="8" fill="{color}"/>'
                f'<text x="{x0 + w + 14:.0f}" y="{y+38}" fill="{t["fg"]}" font-size="24" font-weight="{800 if bold else 500}">{txt}</text>')
    b = (f'<text x="64" y="74" fill="{t["mute"]}" font-family="{MONO}" font-size="20" letter-spacing="2">FINDING THE BROKEN STEP · 445 FAILED RUNS</text>'
         f'<text x="64" y="128" fill="{t["fg"]}" font-size="28" font-weight="700">Picked first try</text>'
         + row(142, "ForkFault", 0.764, "76%", t["accent"], True)
         + row(196, "Rule: last successful action", 0.697, "70%", t["grey"], False)
         + row(250, "Random step", 0.076, "8%", t["grey"], False)
         + f'<line x1="64" y1="330" x2="1136" y2="330" stroke="{t["line"]}" stroke-width="2"/>'
         + f'<text x="64" y="380" fill="{t["fg"]}" font-size="28" font-weight="700">Among its top 3 picks</text>'
         + row(394, "ForkFault", 0.975, "97.5%", t["accent"], True)
         + row(448, "Rule's top 3", 0.953, "95.3%", t["grey"], False)
         + row(502, "Random 3 steps", 0.228, "23%", t["grey"], False)
         + f'<text x="64" y="604" fill="{t["mute"]}" font-size="20">Bar = share of failed runs where the broken step was found. A failed run has 13 agent steps (median).</text>')
    return frame(1200, 640, "Finding the broken step", "Across 445 failed runs, ForkFault picks the broken step first try in 76 percent, against 70 percent for the last-successful-action rule and 8 percent at random. Among its top 3 picks it finds it in 97.5 percent, against 95.3 percent for the rule and 23 percent for 3 random steps.", b, t)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("hero", hero), ("loop", loopproof), ("scoreboard", scoreboard), ("mistakes", mistakes)]:
        for theme, t in THEMES.items():
            (OUT / f"{name}-{theme}.svg").write_text(fn(t), encoding="utf-8")
    print(sorted(p.name for p in OUT.glob("*.svg")))
