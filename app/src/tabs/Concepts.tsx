import { useEffect, useMemo } from "react"
import type { ColumnDef, SortingFn } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { DataTable, num, numTip } from "@/components/DataTable"
import { Num } from "@/components/Stat"
import { Controls } from "@/components/Controls"
import { Detail } from "@/tabs/Detail"
import { useApp } from "@/lib/filters"
import { JUDGE, SRC, cname, f2, nTest, withPct } from "@/lib/data"
import { DEFS } from "@/lib/defs"

type Row = { i: number; id: string; src: string; rank: number; score: number; stratum: string; verdict: string; art: boolean; skew: number | null; out: number; docs: number; docsPct: string; desc: string }
const byAbs: SortingFn<Row> = (a, b, id) => Math.abs(a.getValue<number>(id) ?? 0) - Math.abs(b.getValue<number>(id) ?? 0)

export function Concepts() {
  const { D, skT, art, rows, score, rank, f, set, sel, select } = useApp()
  const c = D.cols
  useEffect(() => { if (sel === null && rows.length) select(rows[0]) }, [rows, sel, select])
  const data = useMemo<Row[]>(() => rows.map((i) => ({
    i, id: cname(c.id[i], c.src[i]), src: SRC[c.src[i]], rank: rank[i] || 1e9, score: score[i], stratum: D.strata[c.stratum[i]].name, art: !!art[i], verdict: art[i] ? "artifact" : JUDGE[c.judge[i]], skew: c.n_in_test[i] ? skT[i] : null,
    out: c.out_test[i], docs: c.n_in_test[i], docsPct: withPct(c.n_in_test[i], nTest(D, c, i, c.stratum[i])), desc: c.src[i] === 1 ? JSON.stringify(c.desc[i]) : c.desc[i],
  })), [rows, c, D, skT, art, score, rank])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "score", header: "Score", cell: (x) => <Num>{x.getValue() === -Infinity ? "n/a" : x.getValue().toFixed(3)}</Num>, ...numTip(DEFS.score) },
    { accessorKey: "rank", header: "Rank", cell: (x) => <Num>{x.getValue() >= 1e9 ? "n/a" : x.getValue()}</Num>, sortDescFirst: false, ...num },
    { accessorKey: "src", header: "Source", cell: (x) => <Badge variant="outline">{x.getValue()}</Badge> },
    { accessorKey: "id", header: "Id", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "stratum", header: "Dominant stratum", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "verdict", header: "Verdict", cell: (x) => x.row.original.art ? <Badge variant="outline" className="border-primary text-primary">artifact</Badge> : <Badge variant="outline">{x.getValue()}</Badge> },
    { accessorKey: "skew", header: "Skew inside", sortingFn: byAbs, sortUndefined: "last", cell: (x) => <Num>{x.getValue() === null ? "n/a" : f2(x.getValue())}</Num>, ...numTip(DEFS.inside) },
    { accessorKey: "out", header: "Skew elsewhere", cell: (x) => <Num>{f2(x.getValue())}</Num>, ...numTip(DEFS.elsewhere) },
    { accessorKey: "docs", header: "Docs", cell: (x) => <Num>{x.row.original.docsPct}</Num>, ...num },
    { accessorKey: "desc", header: "Description", cell: (x) => <span className={`min-w-60 block ${x.row.original.src === SRC[1] ? "whitespace-pre-wrap break-all font-mono text-xs" : ""}`}>{x.getValue()}</span> },
  ]
  return (
    <div className="flex flex-col gap-5">
    <Controls />
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <div className="flex min-w-0 flex-col gap-3">
      <Input type="search" aria-label="Search concepts" placeholder="Search by concept id or words in the description" value={f.q} onChange={(e) => set({ q: e.target.value })} />
      <DataTable columns={columns} data={data} pageSize={40} sorting={[{ id: "score", desc: true }]} rowId={(r) => String(r.i)} selected={sel === null ? null : String(sel)}
        onRowClick={(r) => select(r.i)} empty="No concepts match. Raise the top K or clear the search." />
      </div>
      <Detail />
    </div>
    </div>
  )
}
