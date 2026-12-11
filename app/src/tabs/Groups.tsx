import { useEffect, useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { DataTable, num } from "@/components/DataTable"
import { Heatmap } from "@/components/Heatmap"
import { Scatter } from "@/components/Scatter"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { cname, f2, fmt, load, pct, type Artifact, type Data, type Group, type Matrices } from "@/lib/data"

type Row = { label: number; feature: string; name: string; members: number; coverage: number; docs: number; text: string }
const jit = (i: number) => { const x = Math.sin(i * 78.233) * 43758.5453; return (x - Math.floor(x)) * 0.1 - 0.05 }

// The result of the deduplication. The map shows every group of two or more artifacts by its size and by how much of what its members match the canonical one matches; choosing a group shows the overlap between its members and who the canonical artifact is.
export function Groups({ D, byId, open }: { D: Data; byId: Map<string, Artifact>; open: (id: string) => void }) {
  const [level, setLevel] = useState<"variant" | "type">("variant"), [q, setQ] = useState(""), [hover, setHover] = useState<number | null>(null), [sel, setSel] = useState<number | null>(null), [M, setM] = useState<Matrices | null>(null)
  useEffect(() => { load<Matrices>("matrices").then(setM).catch(() => setM({})) }, [])
  useEffect(() => { setSel(null); setHover(null) }, [level])
  const all = D.groups[level], multi = useMemo(() => all.filter((g) => g.members.length > 1), [all])
  const shownGroup: Group | undefined = multi[hover ?? sel ?? -1]
  const chosen: Group | undefined = sel === null ? undefined : multi[sel]
  const canon = (g: Group) => byId.get(g.canonical)!
  const rows = useMemo<Row[]>(() => all.map((g) => ({ label: g.label, feature: cname(canon(g)), name: canon(g).name, members: g.members.length, coverage: g.coverage, docs: canon(g).n_val_matched, text: g.members.map((m) => `${cname(byId.get(m)!)} ${byId.get(m)!.name}`).join(" ").toLowerCase() })), [all, byId]) // eslint-disable-line react-hooks/exhaustive-deps
  const shown = useMemo(() => { const t = q.trim().toLowerCase(); return t ? rows.filter((r) => r.text.includes(t)) : rows }, [rows, q])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "feature", header: "Canonical feature", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "name", header: "Canonical artifact", cell: (x) => <span className="min-w-60 block">{x.getValue()}</span> },
    { accessorKey: "members", header: "Artifacts in group", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "coverage", header: "Covered by canonical", cell: (x) => <Num>{pct(x.getValue())}</Num>, ...num },
    { accessorKey: "docs", header: "Val matches", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
  ]
  const matrix = chosen && M ? M[`${level}:${chosen.label}`] : undefined
  const sizes = useMemo(() => multi.map((g, i) => g.members.length * Math.exp(jit(i))), [multi]), cover = useMemo(() => multi.map((g) => g.coverage), [multi])
  const variantOf = (id: string) => byId.get(id)!.variant
  const canonRow = matrix && chosen ? matrix.members.indexOf(chosen.canonical) : -1
  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-4">
        <ToggleGroup value={[level]} onValueChange={(v) => v.length && setLevel(v[0] as "variant" | "type")} variant="outline">
          <ToggleGroupItem value="variant">Variants (overlap {D.cuts.variant} or more)</ToggleGroupItem>
          <ToggleGroupItem value="type">Types (overlap {D.cuts.type} or more)</ToggleGroupItem>
        </ToggleGroup>
        <Note>{fmt(all.length)} groups (canonical artifacts) from {fmt(D.artifacts.length)} artifacts. {fmt(all.length - multi.length)} stand alone and are not in the map.</Note>
      </div>
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex min-w-0 flex-col gap-3">
          <Scatter x={sizes} y={cover} cls={multi.map((g) => (g.coverage >= 0.8 ? 1 : 0))} xlog xmin={1.7} xmax={500} ymax={1.05} xticks={[2, 5, 10, 20, 50, 100, 300]} yticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} xlabel="Artifacts in the group" ylabel="Covered by the canonical artifact" legend={["Under 80%", "80% or more"]}
            lines={[{ axis: "y", at: 0.8 }]} hover={hover} sel={sel} onHover={setHover} onSelect={setSel} label="Each group of two or more artifacts by its size and the share of the documents its members match that the canonical artifact matches" />
          <Note>Each square is a group of 2 or more artifacts. Vertical axis: share of the documents matched by any member that the canonical artifact also matches.</Note>
        </div>
        <aside className="flex min-w-0 flex-col gap-2 border p-4 xl:sticky xl:top-4" aria-live="polite">
          {!shownGroup ? <p className="text-sm text-muted-foreground">Select a square.</p> : <>
            <div className="flex items-center gap-2"><Num className="text-sm">{cname(canon(shownGroup))}</Num><Badge variant="outline" className="border-primary text-primary">canonical</Badge></div>
            <h2 className="text-base font-semibold">{canon(shownGroup).name}</h2>
            <p className="text-sm">{canon(shownGroup).description}</p>
            <p className="text-sm text-muted-foreground">{shownGroup.members.length} artifacts. The canonical artifact covers {Math.round(100 * shownGroup.coverage)}%.</p>
          </>}
        </aside>
      </div>
      {chosen && (
        <section className="flex flex-col gap-4 border p-4">
          <h2 className="text-lg font-semibold">{canon(chosen).name} ({chosen.members.length} artifacts)</h2>
          {matrix ? (
            <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
              <Heatmap members={matrix.members} jaccard={matrix.jaccard} canonical={chosen.canonical} block={variantOf} name={(id) => `${cname(byId.get(id)!)} ${byId.get(id)!.name}`} onOpen={open} />
              <div className="flex min-w-0 flex-col gap-2">
                <p className="text-sm text-muted-foreground">Bars show the overlap with the canonical artifact.</p>
                <ul className="flex max-h-[560px] flex-col gap-1 overflow-y-auto text-sm">{matrix.members.map((id, i) => <li key={id}><button type="button" className="flex w-full items-center gap-3 text-left hover:underline" onClick={() => open(id)}>
                  <span className="inline-block h-2 shrink-0 bg-primary" style={{ width: `${Math.round(1.2 * matrix.jaccard[canonRow * matrix.members.length + i])}px` }} /><Num className="w-10 shrink-0 text-xs">{f2(matrix.jaccard[canonRow * matrix.members.length + i] / 100)}</Num>                  <span className="min-w-0"><Num>{cname(byId.get(id)!)}</Num> {byId.get(id)!.name}{id === chosen.canonical && " (canonical)"}</span></button></li>)}</ul>
              </div>
            </div>) : <Note>Loading the overlaps.</Note>}
        </section>)}
      <div className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold">All groups</h2>
        <Input type="search" aria-label="Search groups" placeholder="Search the members of the groups" value={q} onChange={(e) => setQ(e.target.value)} />
        <DataTable columns={columns} data={shown} pageSize={40} sorting={[{ id: "members", desc: true }]} rowId={(r) => String(r.label)}
          onRowClick={(r) => { const i = multi.findIndex((g) => g.label === r.label); if (i >= 0) setSel(i); else open(all.find((g) => g.label === r.label)!.canonical) }} empty="No group matches the search." />
      </div>
    </div>
  )
}
