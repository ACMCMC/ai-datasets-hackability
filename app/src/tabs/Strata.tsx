import { useEffect, useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { DataTable, num } from "@/components/DataTable"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { useApp } from "@/lib/filters"
import { fmt, load, type Coverage } from "@/lib/data"

type Row = { k: number; name: string; nTest: number; arts: number; human: number | null; ai: number | null }

export function Strata() {
  const { D, per, art, set, setTab } = useApp()
  const [cov, setCov] = useState<Coverage | null>(null)
  useEffect(() => { load<Coverage>("coverage").then(setCov).catch(() => {}) }, [])
  // share of the test sample documents of each class in which at least one artifact concept of the stratum fires, at the current filters
  const share = useMemo(() => {
    if (!cov) return null
    const hit = cov.y.map((y) => new Uint8Array(y.length))
    for (const [r, gaps] of Object.entries(cov.fire)) {
      if (!art[+r]) continue
      const h = hit[D.cols.stratum[+r]]
      let d = 0
      for (const g of gaps) { d += g; h[d] = 1 }
    }
    return cov.y.map((y, k) => {
      const n = [0, 0], c = [0, 0]
      for (let j = 0; j < y.length; j++) { const l = y.charCodeAt(j) - 48; n[l]++; c[l] += hit[k][j] }
      return [n[0] ? c[0] / n[0] : null, n[1] ? c[1] / n[1] : null]
    })
  }, [cov, art, D])
  const data = useMemo<Row[]>(() => D.strata.map((s, k) => ({ k, name: s.name, nTest: s.n_test, arts: per[k], human: share ? share[k][0] : null, ai: share ? share[k][1] : null })), [D, per, share])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "name", header: "Stratum", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "nTest", header: "Docs", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "arts", header: "Artifacts", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    ...(["human", "ai"] as const).map((k): ColumnDef<Row, any> => ({ accessorKey: k, header: `Contaminated ${k === "ai" ? "AI" : "human"} docs`, sortUndefined: "last",
      cell: (x) => <Num>{x.getValue() == null ? "" : (x.getValue() * 100).toFixed(1) + "%"}</Num>, ...num })),
  ]
  return (
    <div className="flex flex-col gap-3">
      <Note>Contaminated documents are the share of the test sample documents of the stratum, per class, in which at least 1 artifact of the stratum fires; it follows the filters above. Select a row to list its concepts.</Note>
      <DataTable columns={columns} data={data} sorting={[{ id: "arts", desc: true }]} rowId={(r) => String(r.k)} onRowClick={(r) => { set({ stratum: String(r.k) }); setTab("concepts") }} />
    </div>
  )
}
