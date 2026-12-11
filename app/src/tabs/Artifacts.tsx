import { useMemo } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { DataTable, num } from "@/components/DataTable"
import { Num } from "@/components/Stat"
import { Detail } from "@/tabs/Detail"
import { cname, f2, fmt, type Artifact, type Data, type Overview } from "@/lib/data"

type Row = { id: string; feature: string; name: string; canonical: boolean; group: number; f1: number | undefined; docs: number; text: string }

export function Artifacts({ D, O, byId, point, reasons, sel, select, q, setQ }: { D: Data; O: Overview; byId: Map<string, Artifact>; point: Map<string, number>; reasons: string[] | null; sel: string | null; select: (id: string) => void; q: string; setQ: (q: string) => void }) {
  const canon = useMemo(() => new Set(D.groups.variant.map((g) => g.canonical)), [D])
  const size = useMemo(() => new Map(D.groups.variant.map((g) => [g.label, g.members.length])), [D])
  const data = useMemo<Row[]>(() => D.artifacts.map((a) => ({ id: a.id, feature: cname(a), name: a.name, canonical: canon.has(a.id), group: size.get(a.variant)!, f1: a.validation?.f1 ?? undefined, docs: a.n_val_matched,
    text: `${cname(a)} ${a.name} ${a.description} ${a.regex}`.toLowerCase() })), [D, canon, size])
  const shown = useMemo(() => { const t = q.trim().toLowerCase(); return t ? data.filter((r) => r.text.includes(t)) : data }, [data, q])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "feature", header: "Feature", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "name", header: "Artifact", cell: (x) => <span className="min-w-60 block">{x.getValue()}</span> },
    { accessorKey: "canonical", header: "Canonical", cell: (x) => x.getValue() ? <Badge variant="outline" className="border-primary text-primary">canonical</Badge> : null },
    { accessorKey: "group", header: "In group of", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "f1", header: "Test F1", cell: (x) => <Num>{f2(x.getValue())}</Num>, sortUndefined: "last", ...num },
    { accessorKey: "docs", header: "Val matches", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
  ]
  return (
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <div className="flex min-w-0 flex-col gap-3">
        <Input type="search" aria-label="Search artifacts" placeholder="Search by feature, name, description or regular expression" value={q} onChange={(e) => setQ(e.target.value)} />
        <DataTable columns={columns} data={shown} pageSize={40} sorting={[{ id: "docs", desc: true }]} rowId={(r) => r.id} selected={sel} onRowClick={(r) => select(r.id)} empty="No artifact matches the search." />
      </div>
      {sel && byId.get(sel) ? <Detail D={D} O={O} a={byId.get(sel)!} byId={byId} point={point} reasons={reasons} onSelect={select} /> : <p className="text-sm text-muted-foreground">Select an artifact.</p>}
    </div>
  )
}
