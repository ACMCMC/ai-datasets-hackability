import { useEffect, useMemo, useRef, useState } from "react"

type Line = { axis: "x" | "y"; at: number }
type Props = {
  x: number[]; y: number[]; cls: number[]  // class k is drawn in colors[k], later classes on top of earlier ones
  xlog?: boolean; xmin: number; xmax: number; ymax: number; xticks: number[]; yticks: number[]; xlabel: string; ylabel: string; legend: string[]; colors?: string[]; lines?: Line[]
  hover: number | null; sel: number | null; onHover: (i: number | null) => void; onSelect: (i: number | null) => void; label: string
}
const M = { l: 52, r: 16, t: 14, b: 42 }, RADIUS = 10, GREY = "fill-[#9AA5B1]", PALETTE = [GREY, "fill-primary"]

// A scatter plot of squares that fills the width of its container; the square nearest to the pointer (within RADIUS pixels) is the one hovered or clicked.
export function Scatter({ x, y, cls, xlog, xmin, xmax, ymax, xticks, yticks, xlabel, ylabel, legend, colors = PALETTE, lines = [], hover, sel, onHover, onSelect, label }: Props) {
  const box = useRef<HTMLDivElement>(null), [size, setSize] = useState({ w: 800, h: 560 })
  useEffect(() => {
    const el = box.current!, fit = () => setSize({ w: Math.max(320, el.clientWidth - 16), h: Math.max(420, Math.round(window.innerHeight * 0.72)) })
    fit(); const ro = new ResizeObserver(fit); ro.observe(el); window.addEventListener("resize", fit)
    return () => { ro.disconnect(); window.removeEventListener("resize", fit) }
  }, [])
  const { w, h } = size
  const f = (v: number) => (xlog ? Math.log(v) : v), px = (v: number) => M.l + ((f(v) - f(xmin)) / (f(xmax) - f(xmin))) * (w - M.l - M.r), py = (v: number) => h - M.b - (v / ymax) * (h - M.t - M.b)
  const dots = useMemo(() => x.map((v, i) => ({ x: px(v), y: py(y[i]) })), [x, y, w, h]) // eslint-disable-line react-hooks/exhaustive-deps
  const nearest = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top
    let best = -1, d2 = RADIUS * RADIUS
    for (let i = 0; i < dots.length; i++) { const d = (dots[i].x - mx) ** 2 + (dots[i].y - my) ** 2; if (d <= d2) { d2 = d; best = i } }
    return best < 0 ? null : best
  }
  const ring = (i: number | null, c: string) => i === null ? null : <rect x={dots[i].x - 5} y={dots[i].y - 5} width={10} height={10} fill="none" className={c} strokeWidth={1.5} />
  const square = (i: number, c: string) => <rect key={i} x={dots[i].x - 1.5} y={dots[i].y - 1.5} width={3} height={3} className={c} />
  return (
    <div ref={box} className="w-full border p-2">
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="block select-none" role="img" aria-label={label} style={{ cursor: hover === null ? "default" : "pointer" }}
        onMouseMove={(e) => onHover(nearest(e))} onMouseLeave={() => onHover(null)} onClick={(e) => onSelect(nearest(e))}>
        <g className="stroke-border" strokeWidth={1}>{yticks.map((v) => <line key={v} x1={M.l} x2={w - M.r} y1={py(v)} y2={py(v)} />)}</g>
        {lines.map((l) => l.axis === "y" ? <line key={"y" + l.at} x1={M.l} x2={w - M.r} y1={py(l.at)} y2={py(l.at)} className="stroke-muted-foreground" strokeWidth={1} strokeDasharray="4 3" />
          : <line key={"x" + l.at} x1={px(l.at)} x2={px(l.at)} y1={M.t} y2={h - M.b} className="stroke-muted-foreground" strokeWidth={1} strokeDasharray="4 3" />)}
        <g className="fill-muted-foreground font-mono" fontSize={12}>
          {yticks.map((v) => <text key={v} x={M.l - 6} y={py(v) + 4} textAnchor="end">{v.toFixed(1)}</text>)}
          {xticks.map((t) => <text key={t} x={px(t)} y={h - M.b + 16} textAnchor="middle">{t}</text>)}
        </g>
        {legend.map((_, k) => <g key={k}>{dots.map((_, i) => cls[i] === k && square(i, colors[k]))}</g>)}
        {ring(sel, "stroke-foreground")}{hover !== sel && ring(hover, "stroke-muted-foreground")}
        <text x={(M.l + w - M.r) / 2} y={h - 6} textAnchor="middle" fontSize={12} className="fill-muted-foreground">{xlabel}</text>
        <text transform={`translate(14 ${(M.t + h - M.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize={12} className="fill-muted-foreground">{ylabel}</text>
        <g fontSize={12}>{legend.map((t, k) => <g key={k}><rect x={w - M.r - 150} y={M.t + 4 + 16 * k} width={7} height={7} className={colors[k]} /><text x={w - M.r - 138} y={M.t + 11 + 16 * k} className="fill-foreground">{t}</text></g>)}</g>
      </svg>
    </div>
  )
}
