import { useEffect, useMemo, useState } from "react"
import { Button } from "@/components/ui/button"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { cname, fmt, load, wilson, type Artifact, type Contamination as C } from "@/lib/data"

type Entry = { name: string; members: number[]; docs: [number, number]; hit: [number, number]; ci: [number, number][] | null }
const share = (h: number, n: number) => (n ? h / n : 0)
const pc = (v: number) => `${(100 * v).toFixed(1)}%`

// Which datasets and strata hold the most documents that match an artifact. A stratum is a dataset and domain pair. Documents are the test split; which artifacts count is decided on the validation split.
export function Contamination({ byId, open }: { byId: Map<string, Artifact>; open: (id: string) => void }) {
  const [C, setC] = useState<C | null>(null), [level, setLevel] = useState("dataset"), [cap, setCap] = useState(1), [unit, setUnit] = useState("documents"), [sort, setSort] = useState("all"), [sel, setSel] = useState<string | null>(null)
  useEffect(() => { load<C>("contamination").then(setC).catch(() => {}) }, [])
  const entries = useMemo<Entry[]>(() => {
    if (!C) return []
    const key = (n: string) => (level === "dataset" ? n.split("/")[0] : n), groups = new Map<string, number[]>()
    C.strata.forEach((n, i) => groups.set(key(n), [...(groups.get(key(n)) ?? []), i]))
    const text = unit === "text", size = text ? C.chars : C.docs, hits = text ? C.hit_chars : C.hit
    return [...groups].map(([name, members]) => ({ name, members, docs: [0, 1].map((c) => members.reduce((a, i) => a + size[i][c], 0)) as [number, number], hit: [0, 1].map((c) => members.reduce((a, i) => a + hits[cap][i][c], 0)) as [number, number], ci: text ? C.ci_chars[level][name][cap] : null }))
  }, [C, level, cap, unit])
  const rate = (e: Entry) => (sort === "human" ? share(e.hit[0], e.docs[0]) : sort === "ai" ? share(e.hit[1], e.docs[1]) : sort === "gap" ? share(e.hit[1], e.docs[1]) - share(e.hit[0], e.docs[0]) : share(e.hit[0] + e.hit[1], e.docs[0] + e.docs[1]))
  const rows = useMemo(() => [...entries].sort((a, b) => rate(b) - rate(a)), [entries, sort]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!C) return <Note>Loading.</Note>
  const interval = (e: Entry, c: number) => e.ci ? e.ci[c] : wilson(e.hit[c], e.docs[c]), scale = Math.max(...entries.flatMap((e) => [0, 1].map((c) => interval(e, c)[1]))), chosen = entries.find((e) => e.name === sel)
  const top = chosen ? C.artifacts.filter((a) => a.prevalence <= C.caps[cap]).map((a) => { const cells = a.cells.filter(([t]) => chosen.members.includes(t)), o = unit === "text" ? 3 : 1; return { id: a.id, h: cells.reduce((s, c) => s + c[o], 0), a: cells.reduce((s, c) => s + c[o + 1], 0) } }).filter((x) => x.h + x.a > 0).sort((x, y) => y.h + y.a - x.h - x.a).slice(0, 15) : []
  const bar = (e: Entry, c: number) => { const [lo, hi] = interval(e, c), v = share(e.hit[c], e.docs[c])
    return <span className="relative flex h-2 items-center"><i className="h-full" style={{ width: `${(100 * v) / scale}%`, background: c ? "var(--ai)" : "var(--human)" }} /><i className="absolute h-px bg-foreground" style={{ left: `${(100 * lo) / scale}%`, width: `${(100 * (hi - lo)) / scale}%` }} /></span> }
  const caps = C.caps.map((v, k) => <ToggleGroupItem key={k} value={String(k)}>{v >= 1 ? "any share" : `up to ${100 * v}%`}</ToggleGroupItem>)
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <ToggleGroup value={[level]} onValueChange={(v) => v.length && (setLevel(v[0]), setSel(null))} variant="outline"><ToggleGroupItem value="dataset">Datasets</ToggleGroupItem><ToggleGroupItem value="stratum">Strata</ToggleGroupItem></ToggleGroup>
        <ToggleGroup value={[unit]} onValueChange={(v) => v.length && setUnit(v[0])} variant="outline"><ToggleGroupItem value="documents">Documents</ToggleGroupItem><ToggleGroupItem value="text">Text</ToggleGroupItem></ToggleGroup>
        <div className="flex items-center gap-2"><span className="text-sm text-muted-foreground">Artifacts matching</span><ToggleGroup value={[String(cap)]} onValueChange={(v) => v.length && setCap(+v[0])} variant="outline">{caps}</ToggleGroup><span className="text-sm text-muted-foreground">of validation documents</span></div>
        <div className="flex items-center gap-2"><span className="text-sm text-muted-foreground">Sort by</span><ToggleGroup value={[sort]} onValueChange={(v) => v.length && setSort(v[0])} variant="outline"><ToggleGroupItem value="all">All</ToggleGroupItem><ToggleGroupItem value="human">Human</ToggleGroupItem><ToggleGroupItem value="ai">AI</ToggleGroupItem><ToggleGroupItem value="gap">AI minus human</ToggleGroupItem></ToggleGroup></div>
      </div>
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="flex min-w-0 flex-col gap-2">
          <div className="flex items-center gap-4 text-xs text-muted-foreground"><span className="flex items-center gap-1.5"><i className="inline-block size-2.5 bg-human" />Human {unit}</span><span className="flex items-center gap-1.5"><i className="inline-block size-2.5 bg-ai" />AI {unit}</span></div>
          {rows.map((e) => (
            <button key={e.name} type="button" onClick={() => setSel(e.name)} data-state={sel === e.name ? "selected" : undefined} className="grid grid-cols-[minmax(6rem,12rem)_1fr_4rem] items-center gap-3 p-1 text-left text-xs hover:bg-muted data-[state=selected]:bg-muted">
              <span className="truncate font-mono" title={e.name}>{e.name}</span><span className="flex flex-col gap-0.5">{bar(e, 0)}{bar(e, 1)}</span><Num className="text-right">{pc(share(e.hit[0] + e.hit[1], e.docs[0] + e.docs[1]))}</Num>
            </button>))}
          <Note>{unit === "text" ? "The bar is the share of characters that canonical artifacts match, with a 95% bootstrap interval over documents." : "The bar is the share of documents that match at least one canonical artifact, with the 95% Wilson confidence interval."} The number is the share over both classes.</Note>
        </div>
        <aside className="flex min-w-0 flex-col gap-3 border p-4" aria-live="polite">
          {!chosen ? <p className="text-sm text-muted-foreground">Select a row.</p> : <>
            <h2 className="text-lg font-semibold">{chosen.name}</h2>
            <div className="grid grid-cols-2 gap-2 text-sm">{[0, 1].map((c) => { const [lo, hi] = interval(chosen, c); return <div key={c}>{c ? "AI" : "Human"} {unit}<br /><Num>{pc(share(chosen.hit[c], chosen.docs[c]))}</Num> <span className="text-muted-foreground">({pc(lo)}, {pc(hi)}) of {fmt(chosen.docs[c])}{unit === "text" ? " characters" : ""}</span></div> })}</div>
            <h3 className="text-sm font-medium">Artifacts that match the most documents here</h3>
            <ul className="flex flex-col gap-1 text-sm">{top.map((t) => <li key={t.id}><Button variant="ghost" className="h-auto w-full justify-start whitespace-normal p-1 text-left font-normal" onClick={() => open(t.id)}>
              <Num className="w-28 shrink-0 text-xs">{fmt(t.h)} / {fmt(t.a)}</Num><span><Num>{cname(byId.get(t.id)!)}</Num> {byId.get(t.id)!.name}</span></Button></li>)}</ul>
            <Note>The two numbers are the human and AI {unit === "text" ? "characters" : "documents"} that match the artifact.</Note>
          </>}
        </aside>
      </div>
    </div>
  )
}
