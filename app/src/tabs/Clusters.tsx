import { useEffect, useMemo } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { RiFileCopyLine } from "@remixicon/react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { TableCell, TableRow } from "@/components/ui/table"
import { DataTable, num, numTip } from "@/components/DataTable"
import { Block, Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { useApp } from "@/lib/filters"
import { DEFS } from "@/lib/defs"
import { KIND, f2, fmt, withPct, type Cluster, type Regex } from "@/lib/data"

const pct = (x: number) => (x * 100).toFixed(1)
const f2n = (v: number | null) => (v == null ? "n/a" : f2(v))

function RxCell({ r }: { r?: Regex }) {
  if (!r || !r.pattern) return <span className="text-muted-foreground">none</span>
  const f = r.test ? f2(r.test[0]) : "n/a"
  return r.has ? <Badge variant="outline" className="border-primary text-primary">{f}</Badge> : <Badge variant="outline" className="border-warn text-warn">{f} weak</Badge>
}

function ExGroup({ r, title, k, note, ctl }: { r: Regex; title: string; k: string; note: string; ctl?: boolean }) {
  const ex = r.ex?.[k] as [string, string, string][] | undefined
  if (!ex?.length) return null
  return (
    <div className="flex flex-col gap-1.5">
      <h3 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">{title} <span>({r.ex![`n_${k}`]} on test)</span></h3>
      {note && <Note>{note}</Note>}
      {ex.map((x, n) => <Block key={n} className="max-h-28">{x[0]}<mark className={ctl ? "ctl" : ""}>{x[1]}</mark>{x[2]}</Block>)}
    </div>
  )
}

function RxPanel({ r }: { r?: Regex }) {
  if (!r) return null
  if (!r.pattern) return <div className="flex flex-col gap-2"><Badge variant="outline" className="border-warn text-warn">no regex</Badge><Note>The judge did not produce a working pattern.</Note></div>
  const [t, v] = [r.test, r.val]
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1.5">
        {r.has ? <Badge variant="outline" className="border-primary text-primary">regex found</Badge> : <Badge variant="outline" className="border-warn text-warn">no reliable regex</Badge>}
        <Badge variant="outline">written {r.variant === "after" ? "after the name and description" : "from the examples only"}</Badge>
        {r.repaired && <Badge variant="outline">parentheses auto-closed</Badge>}
      </div>
      <div className="flex flex-col gap-2"><Block className="max-h-36">{r.pattern}</Block>
        <div className="flex items-center gap-3"><Button variant="outline" onClick={() => navigator.clipboard?.writeText(r.pattern).catch(() => {})}><RiFileCopyLine />Copy pattern</Button>
          <span className="text-xs text-muted-foreground">Python <code>regex</code> syntax, inline flags such as (?i) and (?s).</span></div></div>
      <div className="flex flex-wrap gap-1.5">
        <Badge variant="outline">val: skew {v ? f2(v[0]) : "n/a"}, {v ? fmt(v[4]) : "n/a"} documents</Badge>
        {t && <><Badge variant="outline">test: skew {f2(t[0])}, {fmt(t[4])} documents ({(100 * t[2]).toFixed(1)}%)</Badge><Badge variant="outline">AI share of matches {t[1].toFixed(2)}</Badge><Badge variant="outline">fires in {(100 * t[3]).toFixed(0)}% of the documents where the SAE artifact fires</Badge></>}
      </div>
      <ExGroup r={r} k="match" title="Matches in documents where the artifact fires" note="" />
      <ExGroup r={r} k="outside" ctl title="Matches in documents where the artifact does not fire" note="" />
      <ExGroup r={r} k="missed" title="Firing windows the pattern misses" note="The artifact fires on the highlighted window." />
    </div>
  )
}

type Row = Cluster & { stratumName: string }

export function Clusters() {
  const { D, skT, clusters, rx, openCl, setOpenCl, select, setTab } = useApp()
  const data = useMemo<Row[]>(() => (clusters ?? []).map((c) => ({ ...c, stratumName: D.strata[c.stratum].name })), [clusters, D])
  useEffect(() => { if (openCl !== null) document.getElementById(`cl-${openCl}`)?.scrollIntoView({ block: "center" }) }, [openCl, data])
  const ix = useMemo(() => Object.fromEntries(D.cols.id.map((id, i) => [id, i])), [D])
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "type", header: "Type" },
    { accessorKey: "name", header: "Canonical artifact", cell: (x) => <div id={`cl-${x.row.original.id}`} className="min-w-60"><strong>{x.getValue()}</strong><div className="text-xs text-muted-foreground">{x.row.original.desc}{x.row.original.quotes_ok ? "" : " (a quoted string could not be verified)"}</div></div> },
    { accessorKey: "stratumName", header: "Dataset and domain", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "n", header: "Latents", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "coverage_test", header: "Coverage (95% CI)", cell: (x) => { const c = x.row.original; return <Num>{pct(c.coverage_test)}% <span className="text-muted-foreground">({pct(c.cov_lo_test)}-{pct(c.cov_hi_test)})</span></Num> }, ...num },
    { accessorKey: "ai_test", header: "AI share of covered docs", sortUndefined: "last", cell: (x) => { const c = x.row.original; return <Num>{c.ai_test == null ? "n<20" : <>{c.ai_test.toFixed(2)} <span className="text-muted-foreground">({c.ai_lo_test?.toFixed(2)}-{c.ai_hi_test?.toFixed(2)})</span></>}</Num> }, ...num },
    { accessorKey: "skew_test", header: "Skew inside", sortUndefined: "last", cell: (x) => <><Num>{f2n(x.getValue())}</Num>{!x.row.original.repl && <Badge variant="outline" className="ml-1 border-warn text-warn">weak</Badge>}</>, ...numTip(DEFS.inside) },
    { id: "rx", header: "Regex skew", accessorFn: (r) => (rx[r.id]?.pattern && rx[r.id].test ? rx[r.id].test![0] : undefined), sortUndefined: "last", cell: (x) => <RxCell r={rx[x.row.original.id]} />, ...num },
  ]
  return (
    <div className="flex flex-col gap-3">
      <Note>Select an artifact to see its regex, its test scores, and examples. Weak means the regex skew on val is below the artifact threshold.</Note>
      <Note>The SAE splits one artifact over several latents, so we group latents that fire on the same val documents. Select a latent to open it. Coverage, AI share, and skew are measured on the union of the latents.</Note>
      {!clusters ? <p className="text-muted-foreground">Loading canonical artifacts.</p> :
        <DataTable columns={columns} data={data} sorting={[{ id: "coverage_test", desc: true }]} rowId={(r) => String(r.id)} selected={openCl === null ? null : String(openCl)}
          onRowClick={(r) => setOpenCl(openCl === r.id ? null : r.id)}
          expanded={(r) => openCl !== r.id ? null : <>
            <TableRow className="hover:bg-transparent"><TableCell colSpan={columns.length} className="whitespace-normal"><RxPanel r={rx[r.id]} /></TableCell></TableRow>
            {r.concepts.map((cid) => ix[cid]).sort((a, b) => D.cols.n_in_test[b] - D.cols.n_in_test[a]).map((i) => (
              <TableRow key={i} tabIndex={0} className="cursor-pointer" onClick={() => { setTab("concepts"); select(i) }}>
                <TableCell colSpan={columns.length} className="whitespace-normal pl-6 text-xs"><Num>#{D.cols.id[i]}</Num> {D.cols.desc[i].replace(/^The snippets /, "").replace(/^The feature detects /, "")}{" "}
                  <span className="text-muted-foreground">({withPct(D.cols.n_in_test[i], D.strata[D.cols.stratum[i]].n_test)} docs, skew {D.cols.n_in_test[i] ? f2(skT[i]) : "n/a"}, {KIND[D.cols.kind[i]]})</span></TableCell>
              </TableRow>))}
          </>} />}
    </div>
  )
}
