import { useMemo, useState } from "react"
import { RiExternalLinkLine } from "@remixicon/react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Legend } from "@/components/Legend"
import { Note } from "@/components/Text"
import { Def } from "@/components/Def"
import { DEFS } from "@/lib/defs"
import { Num } from "@/components/Stat"
import { useApp } from "@/lib/filters"
import { KIND, SRC, f2, withPct } from "@/lib/data"

const W = 1200, H = 640, M = { l: 80, r: 20, t: 20, b: 55 }
const NOTE = "Each point is a concept of either source, placed by its test skew inside its stratum (absolute) and its test skew in unrelated strata. Blue points are the artifacts: the best concepts by score on val."
type Pt = { x: number; y: number; i: number; a: boolean; s: boolean }

export function SkewMap() {
  const { D, skT, art, rep, f, sel, select, setTab } = useApp()
  const [hover, setHover] = useState<number | null>(null)
  const c = D.cols
  const xr = [0, 0.65], yr = [-0.5, 0.5]
  const xs = (v: number) => M.l + ((v - xr[0]) / (xr[1] - xr[0])) * (W - M.l - M.r)
  const ys = (v: number) => H - M.b - ((v - yr[0]) / (yr[1] - yr[0])) * (H - M.t - M.b)
  const pts = useMemo(() => {
    const out: Pt[] = []
    for (let i = 0; i < c.id.length; i++) {
      if (c.n_in_val[i] < D.defaults.min_fire || (f.source !== "all" && c.src[i] !== +f.source) || (f.kind !== "all" && c.kind[i] !== +f.kind) || (f.stratum !== "all" && c.stratum[i] !== +f.stratum)) continue
      if (!c.n_in_test[i]) continue
      const vx = Math.abs(skT[i]), vy = c.out_test[i]
      out.push({ x: xs(Math.max(xr[0], Math.min(xr[1], vx))), y: ys(Math.max(yr[0], Math.min(yr[1], vy))), i, a: !!art[i], s: c.src[i] === 1 })
    }
    return out.sort((p, q) => +p.a - +q.a)
  }, [c, f, skT, art]) // eslint-disable-line react-hooks/exhaustive-deps
  const near = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * W, y = ((e.clientY - r.top) / r.height) * H
    let best = -1, bd = 400
    for (let k = pts.length - 1; k >= 0; k--) { const d = (pts[k].x - x) ** 2 + (pts[k].y - y) ** 2; if (d < bd) { bd = d; best = pts[k].i } }
    return best < 0 ? null : best
  }
  const shown = hover ?? sel
  const xt = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], yt = [-0.5, -0.25, 0, 0.25, 0.5]
  const mark = (i: number, cls: string) => { const p = pts.find((q) => q.i === i); return p ? <circle cx={p.x} cy={p.y} r={9} fill="none" strokeWidth={2.5} className={cls} /> : null }
  return (
    <div className="flex flex-col gap-3">
      <Note>{NOTE} Hover a point for details, click to select it.</Note>
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-2">
          <div className="border p-2">
            <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full cursor-crosshair select-none" role="img" aria-label="Skew map"
              onPointerMove={(e) => setHover(near(e))} onPointerLeave={() => setHover(null)} onClick={(e) => { const i = near(e); if (i !== null) select(i) }}>
              <g className="stroke-border" strokeWidth={1}>
                {xt.map((v) => <line key={`x${v}`} x1={xs(v)} x2={xs(v)} y1={M.t} y2={H - M.b} />)}
                {yt.map((v) => <line key={`y${v}`} x1={M.l} x2={W - M.r} y1={ys(v)} y2={ys(v)} />)}
              </g>
              <g className="fill-muted-foreground font-mono" fontSize={18}>
                {xt.map((v) => <text key={`xt${v}`} x={xs(v)} y={H - M.b + 24} textAnchor="middle">{v.toFixed(1)}</text>)}
                {yt.map((v) => <text key={`yt${v}`} x={M.l - 8} y={ys(v) + 6} textAnchor="end">{v.toFixed(2)}</text>)}
              </g>
              <g className="fill-muted-foreground" fontSize={18}>
                <text x={(M.l + W - M.r) / 2} y={H - 8} textAnchor="middle">Skew inside dominant stratum, test (absolute)</text>
                <text transform={`translate(20 ${(M.t + H - M.b) / 2}) rotate(-90)`} textAnchor="middle">Skew in unrelated strata, test</text>
              </g>
              {pts.map((p) => p.s ? <rect key={p.i} x={p.x - (p.a ? 3 : 2.4)} y={p.y - (p.a ? 3 : 2.4)} width={p.a ? 6 : 4.8} height={p.a ? 6 : 4.8} className={p.a ? "fill-primary" : "fill-dot"} />
                : <circle key={p.i} cx={p.x} cy={p.y} r={p.a ? 3.2 : 2.6} className={p.a ? "fill-primary" : "fill-dot"} />)}
              {sel !== null && mark(sel, "stroke-spot")}
              {hover !== null && hover !== sel && mark(hover, "stroke-foreground")}
            </svg>
          </div>
          <Legend items={[["var(--primary)", "Artifact (top K by score)"], ["var(--dot)", "Other concept"], ["var(--spot)", "Selected"]]} />
          <Note>Circles are SAE concepts and squares are shared substrings.</Note>
        </div>
        <aside className="flex min-w-0 flex-col gap-3 border p-4" aria-label="Point details">
          {shown === null ? <p className="text-sm text-muted-foreground">Hover or click a point to see the concept.</p> : (
            <>
              <h2 className="text-base font-semibold">Concept <span className="font-mono text-spot">{c.id[shown]}</span> <span className="text-sm font-normal text-muted-foreground">{hover !== null && hover !== sel ? "(hover)" : "(selected)"}</span></h2>
              <p className={c.src[shown] === 1 ? "whitespace-pre-wrap break-all font-mono text-sm" : "text-sm"}>{c.src[shown] === 1 ? JSON.stringify(c.desc[shown]) : (c.desc[shown] || "No description.")}</p>
              <div className="flex flex-wrap gap-1.5">
                {art[shown] ? <Badge variant="outline" className="border-primary text-primary">artifact</Badge> : <Badge variant="outline">{KIND[c.kind[shown]] ?? "not judged"}</Badge>}
                <Badge variant="outline">{SRC[c.src[shown]]}</Badge>
                {art[shown] ? <Badge variant="outline" className={rep[shown] ? "" : "border-warn text-warn"}>{rep[shown] ? "replicates on test" : "does not replicate"}</Badge> : null}
                {c.look[shown] === 2 && <Badge variant="outline">second look</Badge>}
                <Badge variant="outline">{D.strata[c.stratum[shown]].name}</Badge>
              </div>
              <div className="grid grid-cols-[auto_minmax(0,1fr)] border text-sm">
                <div className="col-span-2 bg-muted p-2 font-mono text-xs uppercase text-muted-foreground">Test documents</div>
                {([["Firing documents", withPct(c.n_in_test[shown], D.strata[c.stratum[shown]].n_test)], ["AI share of them", c.n_in_test[shown] ? c.ai_test[shown].toFixed(2) : "n/a"],
                  [<Def key="i" tip={DEFS.inside}>Skew inside</Def>, c.n_in_test[shown] ? f2(skT[shown]) : "n/a"], [<Def key="e" tip={DEFS.elsewhere}>Skew elsewhere</Def>, f2(c.out_test[shown])]] as [React.ReactNode, string][]).map(([k, a], n) =>
                  <div key={n} className="contents"><div className="border-t p-2 text-muted-foreground">{k}</div><Num className="border-t p-2">{a}</Num></div>)}
              </div>
              <div><Button variant="outline" onClick={() => { select(shown); setTab("concepts") }}><RiExternalLinkLine />Open in concepts</Button></div>
            </>)}
        </aside>
      </div>
    </div>
  )
}
