import { useMemo, useState } from "react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Scatter } from "@/components/Scatter"
import { WhereItFires } from "@/components/WhereItFires"
import { Stage1, Stage2 } from "@/components/Internals"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { f2, fmt, type Artifact, type Data, type Overview } from "@/lib/data"

const jitter = (i: number) => { const x = Math.sin(i * 12.9898) * 43758.5453; return (x - Math.floor(x)) * 0.2 - 0.1 }  // fixed jitter: the counts are integers

// Absolute stratum skew against the number of strata that hold half of a feature's activations, for every annotated feature. Hover shows a feature in the side panel, click keeps it, and "Inspect further" opens what the judge read and, for an artifact, how its expression was made and checked.
export function SkewPlot({ D, O, byKey, reasons, open }: { D: Data; O: Overview; byKey: Map<string, Artifact>; reasons: string[] | null; open: (id: string) => void }) {
  const p = O.points, [hover, setHover] = useState<number | null>(null), [sel, setSel] = useState<number | null>(null), [inspect, setInspect] = useState(false)
  const x = useMemo(() => p.k_half.map((k, i) => k * Math.exp(jitter(i))), [p]), y = useMemo(() => p.skew.map(Math.abs), [p])
  const shown = hover ?? sel, at = (i: number | null) => (i === null ? undefined : byKey.get(`${p.layer[i]}.${p.feature[i]}`))
  const art = at(shown), n = p.verdict.filter((v) => v === 1).length, canon = useMemo(() => new Set(D.groups.variant.map((g) => g.canonical)), [D]), level = (i: number) => (p.verdict[i] === 0 ? 0 : p.verdict[i] === 1 ? (canon.has(at(i)?.id ?? "") ? 3 : 2) : 1)
  return (
    <div className="flex flex-col gap-5">
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex min-w-0 flex-col gap-3">
          <Scatter x={x} y={y} cls={p.verdict.map((_, i) => level(i))} colors={["fill-[#9AA5B1]", "fill-chart-1", "fill-chart-2", "fill-chart-3"]} xlog xmin={0.85} xmax={65} ymax={Math.max(...y) * 1.05} xticks={[1, 2, 5, 10, 20, 50]} yticks={[0, 0.2, 0.4, 0.6, 0.8]} xlabel="Strata for half of the activations" ylabel="Absolute stratum skew" legend={["Not shortlisted", "Shortlisted", "Artifact", "Canonical artifact"]}
            lines={[{ axis: "y", at: p.threshold }, { axis: "x", at: p.median_k }]} hover={hover} sel={sel} onHover={setHover} onSelect={setSel} label="Absolute stratum skew against the number of strata that hold half of the activations, for every annotated feature" />
          <Note>Each square is one of {fmt(p.k_half.length)} features, {fmt(n)} of them artifacts after stage 2, {fmt(canon.size)} canonical after stage 3. Vertical axis: absolute stratum skew. Horizontal axis: strata (of 70) that hold half of the activations, on a log scale. Dashed lines mark the skew threshold ({p.threshold}) and the median ({p.median_k}).</Note>
        </div>
        <aside className="flex min-w-0 flex-col gap-3 border p-4 xl:sticky xl:top-4" aria-live="polite">
          {shown === null ? <p className="text-sm text-muted-foreground">Select a square.</p> : <>
            <div className="flex flex-wrap items-center gap-2"><Num className="text-sm">L{p.layer[shown]}.{p.feature[shown]}</Num>
              {p.verdict[shown] === 1 ? <Badge variant="outline" className="border-primary text-primary">{level(shown) === 3 ? "canonical artifact" : "artifact"}</Badge> : p.verdict[shown] === 2 ? <Badge variant="outline">shortlisted, rejected in stage 2</Badge> : <Badge variant="outline">not shortlisted</Badge>}</div>
            <div className="grid grid-cols-2 gap-2 text-sm"><div>Stratum skew <Num>{f2(p.skew[shown])}</Num></div><div>Strata for half <Num>{p.k_half[shown]}</Num></div></div>
            <div><h3 className="mb-1 text-sm font-medium">Where it fires</h3><WhereItFires O={O} idx={shown} compact /></div>
            {art && <><h2 className="text-base font-semibold">{art.name}</h2><p className="text-sm">{art.description}</p></>}
            <div><h3 className="text-sm font-medium">Stage 1 reason</h3><p className="text-sm">{reasons ? reasons[shown] : "Loading."}</p></div>
            <div className="flex flex-wrap gap-2"><Button onClick={() => { setSel(shown); setInspect(true) }}>Inspect further</Button>{art && <Button variant="outline" onClick={() => open(art.id)}>Open the artifact</Button>}</div>
          </>}
        </aside>
      </div>
      {inspect && sel !== null && (
        <section className="flex flex-col gap-6 border p-4">
          <div className="flex items-center justify-between gap-3"><h2 className="text-lg font-semibold"><Num>L{p.layer[sel]}.{p.feature[sel]}</Num>{at(sel) ? `: ${at(sel)!.name}` : ""}</h2><Button variant="outline" onClick={() => setInspect(false)}>Close</Button></div>
          <Stage1 O={O} idx={sel} reason={reasons?.[sel]} />
          {p.verdict[sel] > 0 ? <Stage2 D={D} O={O} idx={sel} open={open} /> : <Note>Not shortlisted in stage 1, so it did not go through stage 2.</Note>}
        </section>)}
    </div>
  )
}
