import { useEffect, useMemo } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { TableCell, TableRow } from "@/components/ui/table"
import { DataTable, num, numTip } from "@/components/DataTable"
import { Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { useApp } from "@/lib/filters"
import { DEFS } from "@/lib/defs"
import { SRC, cname, f2, nTest, withPct, type Cluster } from "@/lib/data"

const pct = (x: number) => (x * 100).toFixed(1)
const f2n = (v: number | null) => (v == null ? "n/a" : f2(v))

type Row = Cluster & { stratumName: string }

export function Clusters() {
  const { D, skT, clusters, openCl, setOpenCl, select, setTab } = useApp()
  const data = useMemo<Row[]>(() => (clusters ?? []).map((c) => ({ ...c, stratumName: D.strata[c.stratum].name })), [clusters, D])
  useEffect(() => { if (openCl !== null) document.getElementById(`cl-${openCl}`)?.scrollIntoView({ block: "center" }) }, [openCl, data])
  const ix = useMemo(() => Object.fromEntries(D.cols.id.map((id, i) => [id, i])), [D])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "type", header: "Type" },
    { accessorKey: "name", header: "Canonical artifact", cell: (x) => <div id={`cl-${x.row.original.id}`} className="min-w-60"><strong>{x.getValue()}</strong><div className="text-xs text-muted-foreground">{x.row.original.desc}</div></div> },
    { accessorKey: "stratumName", header: "Dataset and domain", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "n", header: "Members", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "coverage_test", header: "Coverage (95% CI)", cell: (x) => { const c = x.row.original; return <Num>{pct(c.coverage_test)}% <span className="text-muted-foreground">({pct(c.cov_lo_test)}-{pct(c.cov_hi_test)})</span></Num> }, ...num },
    { accessorKey: "ai_test", header: "AI share of covered docs", sortUndefined: "last", cell: (x) => { const c = x.row.original; return <Num>{c.ai_test == null ? "n<20" : <>{c.ai_test.toFixed(2)} <span className="text-muted-foreground">({c.ai_lo_test?.toFixed(2)}-{c.ai_hi_test?.toFixed(2)})</span></>}</Num> }, ...num },
    { accessorKey: "skew_test", header: "Skew inside", sortUndefined: "last", cell: (x) => <><Num>{f2n(x.getValue())}</Num>{!x.row.original.repl && <Badge variant="outline" className="ml-1 border-warn text-warn">weak</Badge>}</>, ...numTip(DEFS.inside) },
  ]
  return (
    <div className="flex flex-col gap-3">
      <Note>Concepts that fire on the same documents are one canonical artifact, represented by the best by score. Select an artifact to list its members; coverage, AI share and skew are those of the union of the members on the test sample, and weak means the representative does not replicate on test.</Note>
            {!clusters ? <p className="text-muted-foreground">Loading canonical artifacts.</p> :
        <DataTable columns={columns} data={data} sorting={[{ id: "coverage_test", desc: true }]} rowId={(r) => String(r.id)} selected={openCl === null ? null : String(openCl)}
          onRowClick={(r) => setOpenCl(openCl === r.id ? null : r.id)}
          expanded={(r) => openCl !== r.id ? null : <>
            {r.concepts.map((cid) => ix[cid]).sort((a, b) => D.cols.n_in_test[b] - D.cols.n_in_test[a]).map((i) => (
              <TableRow key={i} tabIndex={0} className="cursor-pointer" onClick={() => { setTab("concepts"); select(i) }}>
                <TableCell colSpan={columns.length} className="whitespace-normal pl-6 text-xs"><Num>{cname(D.cols.id[i], D.cols.src[i])}</Num> {D.cols.src[i] === 1 ? JSON.stringify(D.cols.desc[i]) : D.cols.desc[i]}{" "}
                  <span className="text-muted-foreground">({withPct(D.cols.n_in_test[i], nTest(D, D.cols, i, D.cols.stratum[i]))} docs, skew {D.cols.n_in_test[i] ? f2(skT[i]) : "n/a"}, {SRC[D.cols.src[i]]})</span></TableCell>
              </TableRow>))}
          </>} />}
    </div>
  )
}
