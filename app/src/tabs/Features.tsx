import { useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { DataTable, num } from "@/components/DataTable"
import { Stage1, Stage2 } from "@/components/Internals"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { f2, fmt, type Artifact, type Data, type Overview } from "@/lib/data"

type Row = { i: number; id: string; verdict: number; stage1: boolean; layer: number; skew: number; k: number; both: boolean; reason: string }

// Every annotated feature, shortlisted or not, to read what the judge saw and why it decided as it did.
export function Features({ D, O, byKey, reasons, open }: { D: Data; O: Overview; byKey: Map<string, Artifact>; reasons: string[] | null; open: (id: string) => void }) {
  const p = O.points, [kind, setKind] = useState("all"), [q, setQ] = useState(""), [sel, setSel] = useState<number | null>(null)
  const data = useMemo<Row[]>(() => p.k_half.map((k, i) => ({ i, id: `L${p.layer[i]}.${p.feature[i]}`, verdict: p.verdict[i], stage1: p.stage1[i] === 1, layer: p.layer[i], skew: p.skew[i], k, both: Math.abs(p.skew[i]) >= p.threshold && k <= p.median_k, reason: reasons?.[i] ?? "" })), [p, reasons])
  const shown = useMemo(() => { const t = q.trim().toLowerCase(); return data.filter((r) => (kind === "all" || (kind === "artifact" && r.verdict === 1) || (kind === "rejected" && r.verdict === 2) || (kind === "not" && !r.stage1)) && (!t || r.id.toLowerCase() === t || r.reason.toLowerCase().includes(t))) }, [data, kind, q])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "id", header: "Feature", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "verdict", header: "Verdict", cell: (x) => x.getValue() === 1 ? <Badge variant="outline" className="border-primary text-primary">artifact</Badge> : x.getValue() === 2 ? <Badge variant="outline">shortlisted, rejected in stage 2</Badge> : x.getValue() === 3 ? <Badge variant="outline">no valid reply</Badge> : <Badge variant="outline">not shortlisted</Badge> },
    { accessorKey: "skew", header: "Stratum skew", cell: (x) => <Num>{f2(x.getValue())}</Num>, sortingFn: (a, b, id) => Math.abs(a.getValue<number>(id)) - Math.abs(b.getValue<number>(id)), ...num },
    { accessorKey: "k", header: "Strata for half", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "both", header: "Both filters", cell: (x) => <Num>{x.getValue() ? "yes" : "no"}</Num> },
    { accessorKey: "reason", header: "Stage 1 reason", cell: (x) => <span className="line-clamp-2 min-w-72 block">{x.getValue()}</span> },
  ]
  const art = sel === null ? undefined : byKey.get(`${p.layer[sel]}.${p.feature[sel]}`)
  return (
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <ToggleGroup value={[kind]} onValueChange={(v) => v.length && setKind(v[0])} variant="outline"><ToggleGroupItem value="all">All</ToggleGroupItem><ToggleGroupItem value="artifact">Artifacts</ToggleGroupItem><ToggleGroupItem value="rejected">Rejected in stage 2</ToggleGroupItem><ToggleGroupItem value="not">Not shortlisted</ToggleGroupItem></ToggleGroup>
          <Note>{fmt(shown.length)} of {fmt(data.length)} features</Note>
        </div>
        <Input type="search" aria-label="Search features" placeholder="Search by feature id (L7.5903) or words in the stage 1 reason" value={q} onChange={(e) => setQ(e.target.value)} />
        <DataTable columns={columns} data={shown} pageSize={40} sorting={[{ id: "skew", desc: true }]} rowId={(r) => String(r.i)} selected={sel === null ? null : String(sel)} onRowClick={(r) => setSel(r.i)} empty="No feature matches." />
      </div>
      {sel === null ? <p className="text-sm text-muted-foreground">Select a feature.</p> : (
        <div className="flex min-w-0 flex-col gap-6 border p-4">
          <h2 className="text-lg font-semibold"><Num>L{p.layer[sel]}.{p.feature[sel]}</Num>{art ? `: ${art.name}` : ""}</h2>
          <Stage1 O={O} idx={sel} reason={reasons?.[sel]} />
          {p.verdict[sel] > 0 ? <Stage2 D={D} O={O} idx={sel} open={open} /> : <Note>Not shortlisted in stage 1, so it did not go through stage 2.</Note>}
        </div>)}
    </div>
  )
}
