"""Dependency-free plots of the adjacent LB-GQA rank sweep."""
from math import log2

from latent_runs import LADDER


def plot(rows, path):
    models = list(dict.fromkeys(row["model"] for row in rows))
    colors = ["#1565ab", "#008260", "#7c50a8", "#c85b13"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="695" '
           'viewBox="0 0 1000 695" font-family="Arial,sans-serif" font-size="14" fill="#202938">',
           '<rect width="100%" height="100%" fill="white"/>']
    for i, model in enumerate(models):
        x = 52 + 235*i
        svg.append(f'<circle cx="{x}" cy="24" r="5" fill="{colors[i]}"/>'
                   f'<text x="{x+12}" y="29">{model.upper()}</text>')
    for row, mode in enumerate(("raw", "gain-adjusted")):
        for col, (key, label) in enumerate((("write-read", "Weight overlap"),
                                             ("write-energy", "Write energy"))):
            x, y = 66 + 490*col, 283 + 310*row
            svg.append(f'<text x="{x}" y="{y-214}" font-weight="bold">{label} (%) / {mode}</text>')
            for v in range(0, 101, 20):
                yy = y - 2*v
                svg.append(f'<path d="M{x} {yy}h405" stroke="#dee4ea"/>'
                           f'<text x="{x-10}" y="{yy+5}" text-anchor="end">{v}</text>')
            for power in range(7):
                svg.append(f'<text x="{x+67.5*power}" y="{y+22}" text-anchor="middle">'
                           f'{100*2**(power-6):g}</text>')
            svg.append(f'<text x="{x+203}" y="{y+46}" text-anchor="middle">Rank / latent width (%)</text>')
            for model, color in zip(models, colors):
                width = LADDER[model.split("-")[0]][2] // 2
                points = {}
                for r in rows:
                    if (r["model"], r["mode"], r["distance"], r["comparison"]) != (
                            model, mode, "adjacent", key):
                        continue
                    k = width if r["space"] == "full" else int(r["space"][3:])
                    points[k] = (x + 67.5*log2(64*k/width), y - 200*r["overlap"])
                coords = " ".join(f"{a:.2f},{b:.2f}" for _, (a, b) in sorted(points.items()))
                svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2" fill="none"/>')
                for a, b in points.values():
                    svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="{color}"/>')
    path.write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")
