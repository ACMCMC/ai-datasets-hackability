import { useEffect, useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { DataTable, num } from "@/components/DataTable"
import { Pick } from "@/components/Pick"
import { Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { load, f3, type Det, type DetSet } from "@/lib/data"

const name = (d: string) => (/^ft-s\d$/.test(d) ? `ours, seed ${d.slice(4)}` : d)
const sg = (v: number | null, lo: number, hi: number) => v === null ? null : <Num>{f3(v)} <span className="text-muted-foreground">({f3(lo)}, {f3(hi)})</span></Num>

const columns: ColumnDef<Det, any>[] = [
  { id: "name", header: "Group or detector", accessorFn: (r) => (r.det ? name(r.g.slice(10)) : r.g), cell: (x) => <span className={x.row.original.det ? "pl-4" : "font-semibold"}>{x.getValue()}</span> },
  { accessorKey: "n", header: "Edited docs", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
  { accessorKey: "shift_ai_diff", header: "AI documents, artifact minus random", cell: (x) => sg(x.getValue(), x.row.original.shift_ai_diff_lo, x.row.original.shift_ai_diff_hi), ...num },
  { accessorKey: "shift_human_diff", header: "Human documents, artifact minus random", cell: (x) => sg(x.getValue(), x.row.original.shift_human_diff_lo, x.row.original.shift_human_diff_hi), ...num },
  { accessorKey: "flag_ai_orig", header: "AI flagged: original / removed / control", cell: (x) => { const r = x.row.original; return <Num>{r.flag_ai_orig.toFixed(3)} / {r.flag_ai_clean.toFixed(3)} / {r.flag_ai_random.toFixed(3)}</Num> }, ...num },
  { accessorKey: "auc_orig", header: "AUROC: original / removed / control", cell: (x) => { const r = x.row.original; return <Num>{r.auc_orig.toFixed(3)} / {r.auc_clean.toFixed(3)} / {r.auc_random.toFixed(3)}</Num> }, ...num },
  { accessorKey: "auc_diff", header: "AUROC change, removed minus control", cell: (x) => sg(x.getValue(), x.row.original.auc_diff_lo, x.row.original.auc_diff_hi), ...num },
]

export function Detectors() {
  const [DT, setDT] = useState<DetSet[] | null>(null), [k, setK] = useState("0"), [err, setErr] = useState(false)
  useEffect(() => { load<DetSet[]>("detectors").then(setDT).catch(() => setErr(true)) }, [])
  const data = useMemo(() => DT?.[+k]?.rows ?? [], [DT, k])
  if (err) return <p className="text-muted-foreground">The detector results could not be loaded.</p>
  if (!DT) return <p className="text-muted-foreground">Loading detector results.</p>
  return (
    <div className="flex flex-col gap-3">
      <Note>Change in each group's AI score (in SD of the original scores) when we delete the artifact text, minus the change when we delete random windows. Intervals are 95% bootstrap. AUROC is measured on the edited documents of both classes. Third-party detectors read the first 512 tokens, and DeTeCtive is a nearest-neighbor vote, so only its shifts count.</Note>
      <div><Pick id="detset" label="Removal protocol" value={k} onChange={setK} options={DT.map((x, i) => ({ value: String(i), label: x.name }))} /></div>
      <DataTable key={k} columns={columns} data={data} rowId={(r) => r.g} />
    </div>
  )
}
