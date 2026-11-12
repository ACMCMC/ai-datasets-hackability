import { useMemo } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { DataTable, num, numTip } from "@/components/DataTable"
import { Controls } from "@/components/Controls"
import { Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { Def } from "@/components/Def"
import { Detail } from "@/tabs/Detail"
import { useApp } from "@/lib/filters"
import { DEFS } from "@/lib/defs"
import { JUDGE, cname, f2, fmt, nTest, withPct, type Cluster } from "@/lib/data"

const pct = (x: number) => (x * 100).toFixed(1)
const f2n = (v: number | null) => (v == null ? "n/a" : f2(v))

type Row = Cluster & { stratumName: string; score: number; found: string; nFeat: number; nSub: number; judges: string }

function Panel({ cl }: { cl: Cluster }) {
  const { D, sk, skT, score, rank, rep, art, f, sel, select } = useApp()
  const c = D.cols, ix = useMemo(() => Object.fromEntries(c.id.map((id, i) => [id, i])), [c])
  const st = D.strata[cl.stratum], r = ix[cl.rep]
  const members = cl.concepts.map((id) => ix[id])
  const tally = [1, 2, 3, 0].map((j) => [JUDGE[j], members.filter((i) => c.judge[i] === j).length] as const).filter(([, n]) => n)
  const rows: [React.ReactNode, string][] = [
    ["Test documents of the stratum (sample)", fmt(cl.cov_n)],
    ["Covered by the union of the members", withPct(cl.cov_k, cl.cov_n)],
    ["AI documents among the covered", cl.cov_k ? `${fmt(cl.cov_ai)} of ${fmt(cl.cov_k)} (${cl.ai_test?.toFixed(2)})` : "n/a"],
    ["Stratum AI share (test)", st.base_test.toFixed(2)],
    [<Def key="v" tip={DEFS.inside}>Skew inside, representative, val</Def>, f2n(cl.skew_val)],
    [<Def key="t" tip={DEFS.inside}>Skew inside, representative, test</Def>, f2n(cl.skew_test)],
    [<Def key="e" tip={DEFS.elsewhere}>Skew elsewhere, representative, val and test</Def>, `${f2(c.out_val[r])} and ${f2(c.out_test[r])}`],
    [<Def key="s" tip={DEFS.score}>Score of the representative</Def>, score[r] === -Infinity ? "n/a" : `${score[r].toFixed(3)} (rank ${rank[r] ? fmt(rank[r]) : "n/a"}, ${art[r] ? `within the top ${fmt(f.topK)}` : "outside the top K or tagged not an artifact"})`],
    ["Replicates on test", rep[r] ? "yes" : "no"],
    ["Members by the judge", tally.map(([j, n]) => `${n} ${j}`).join(", ")],
  ]
  return (
    <div className="flex flex-col gap-4 border p-4">
      <div className="flex flex-col gap-2">
        <h2 className="text-base font-semibold">Canonical artifact <span className="font-mono text-spot">#{cl.id}</span></h2>
        <p className="whitespace-pre-wrap break-all text-sm">{cl.name}</p>
        {cl.desc && <p className="text-xs text-muted-foreground">{cl.desc}</p>}
        <div className="flex flex-wrap gap-1.5"><Badge variant="outline">{cl.type}</Badge><Badge variant="outline">{st.name}</Badge><Badge variant="outline">{cl.n} {cl.n === 1 ? "member" : "members"}</Badge></div>
      </div>
      <div className="grid grid-cols-[auto_minmax(0,1fr)] border text-sm">
        {rows.map(([k, a], n) => <div key={n} className="contents"><div className={`p-2 text-muted-foreground ${n ? "border-t" : ""}`}>{k}</div><Num className={`p-2 ${n ? "border-t" : ""}`}>{a}</Num></div>)}
      </div>
      <div className="flex flex-col gap-1.5">
        <h3 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">Members ({members.length}); select one to read it in full below</h3>
        <div className="max-h-96 overflow-auto border">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-muted text-left font-mono uppercase text-muted-foreground"><tr>
              {["Id", "Source", "Judge", "Score", "Docs test", "AI share", "Skew val", "Skew test", "Skew elsewhere", "Description"].map((h, n) => <th key={h} className={`p-1.5 font-normal ${n > 2 && n < 9 ? "text-right" : ""}`}>{h}</th>)}</tr></thead>
            <tbody>{[...members].sort((a, b) => (score[b] === score[a] ? 0 : score[b] - score[a])).map((i) => (
              <tr key={i} tabIndex={0} data-state={sel === i ? "selected" : undefined} className="cursor-pointer border-t align-top hover:bg-muted data-[state=selected]:bg-muted" onClick={() => select(i)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), select(i))}>
                <td className="p-1.5 font-mono">{cname(c.id[i], c.src[i])}</td>
                <td className="p-1.5">{c.src[i] ? "substring" : "feature"}</td>
                <td className="p-1.5">{JUDGE[c.judge[i]]}</td>
                <Num className="p-1.5 text-right">{score[i] === -Infinity ? "n/a" : score[i].toFixed(3)}</Num>
                <Num className="p-1.5 text-right">{withPct(c.n_in_test[i], nTest(D, c, i, c.stratum[i]))}</Num>
                <Num className="p-1.5 text-right">{c.n_in_test[i] ? c.ai_test[i].toFixed(2) : "n/a"}</Num>
                <Num className="p-1.5 text-right">{c.n_in_val[i] ? f2(sk[i]) : "n/a"}</Num>
                <Num className="p-1.5 text-right">{c.n_in_test[i] ? f2(skT[i]) : "n/a"}</Num>
                <Num className="p-1.5 text-right">{f2(c.out_val[i])}</Num>
                <td className={`p-1.5 ${c.src[i] ? "whitespace-pre-wrap break-all font-mono" : ""}`}>{c.src[i] ? JSON.stringify(c.desc[i]) : c.desc[i]}</td></tr>))}</tbody>
          </table>
        </div>
      </div>
      <div className="flex flex-col gap-1.5">
        <h3 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">Why these members are one artifact</h3>
        {cl.links.length ? <>
          <Note>Each row is a feature and a substring group that fire on the same documents of the stratum (val and test sample documents). The correlation is class-adjusted: the label's own effect on both is removed first.</Note>
          <div className="max-h-72 overflow-auto border">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-muted text-left font-mono uppercase text-muted-foreground"><tr>{["Feature", "Substring", "Shared docs", "Feature docs", "Substring docs", "Class-adjusted r", "Pooled r"].map((h, n) => <th key={h} className={`p-1.5 font-normal ${n > 1 ? "text-right" : ""}`}>{h}</th>)}</tr></thead>
              <tbody>{[...cl.links].sort((a, b) => b[3] - a[3]).map((l, n) => (
                <tr key={n} className="border-t"><td className="p-1.5 font-mono">{cname(l[0], 0)}</td><td className="p-1.5 font-mono">{cname(l[1], 1)}</td>
                  <Num className="p-1.5 text-right">{fmt(l[2])}</Num><Num className="p-1.5 text-right">{fmt(l[5])}</Num><Num className="p-1.5 text-right">{fmt(l[6])}</Num><Num className="p-1.5 text-right">{l[3].toFixed(3)}</Num><Num className="p-1.5 text-right">{l[4].toFixed(3)}</Num></tr>))}</tbody>
            </table>
          </div></> : <span className="text-sm text-muted-foreground">Found by one source only, so no cross-source link: {cl.n > 1 ? `its ${cl.n} members were grouped inside that source` : "a single concept"}.</span>}
      </div>
    </div>
  )
}

export function Clusters() {
  const { D, score, rows, clusters, openCl, setOpenCl, select } = useApp()
  const ix = useMemo(() => Object.fromEntries(D.cols.id.map((id, i) => [id, i])), [D])
  // the filters above apply to the members: an artifact is listed when at least one of its members matches
  const shown = useMemo(() => new Set(rows), [rows])
  const data = useMemo<Row[]>(() => (clusters ?? []).filter((c) => c.concepts.some((id) => shown.has(ix[id]))).map((c) => {
    const nf = c.concepts.filter((id) => D.cols.src[ix[id]] === 0).length, nsub = c.concepts.length - nf
    return { ...c, stratumName: D.strata[c.stratum].name, score: score[ix[c.rep]], nFeat: nf, nSub: nsub, judges: JUDGE[D.cols.judge[ix[c.rep]]],
      found: [nf ? `${nf} feature${nf > 1 ? "s" : ""}` : "", nsub ? `${nsub} substring group${nsub > 1 ? "s" : ""}` : ""].filter(Boolean).join(" + ") }
  }), [clusters, D, shown, ix, score])
  const open = clusters?.find((c) => c.id === openCl) ?? null
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "score", header: "Score", cell: (x) => <Num>{x.getValue() === -Infinity ? "n/a" : x.getValue().toFixed(3)}</Num>, ...numTip(DEFS.score) },
    { accessorKey: "found", header: "Found by" },
    { accessorKey: "name", header: "Canonical artifact", cell: (x) => <div className="min-w-48"><strong className="whitespace-pre-wrap break-all">{x.getValue()}</strong><div className="text-xs text-muted-foreground">{x.row.original.desc}</div></div> },
    { accessorKey: "stratumName", header: "Dataset and domain", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "judges", header: "Judge (representative)" },
    { accessorKey: "n", header: "Members", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "coverage_test", header: "Coverage (95% CI)", cell: (x) => { const c = x.row.original; return <Num>{pct(c.coverage_test)}% <span className="text-muted-foreground">({pct(c.cov_lo_test)}-{pct(c.cov_hi_test)})</span><div className="text-xs text-muted-foreground">{fmt(c.cov_k)} of {fmt(c.cov_n)}</div></Num> }, ...num },
    { accessorKey: "ai_test", header: "AI share of covered docs", sortUndefined: "last", cell: (x) => { const c = x.row.original; return <Num>{c.ai_test == null ? "n<20" : <>{c.ai_test.toFixed(2)} <span className="text-muted-foreground">({c.ai_lo_test?.toFixed(2)}-{c.ai_hi_test?.toFixed(2)})</span></>}</Num> }, ...num },
    { accessorKey: "skew_val", header: "Skew val", sortUndefined: "last", cell: (x) => <Num>{f2n(x.getValue())}</Num>, ...numTip(DEFS.inside) },
    { accessorKey: "skew_test", header: "Skew test", sortUndefined: "last", cell: (x) => <><Num>{f2n(x.getValue())}</Num>{!x.row.original.repl && <Badge variant="outline" className="ml-1 border-warn text-warn">weak</Badge>}</>, ...numTip(DEFS.inside) },
  ]
  return (
    <div className="flex flex-col gap-3">
      <Controls />
      <Note>Concepts that fire on the same documents are one canonical artifact, represented by the best by score. Select an artifact to see every number we have for it, its members, the evidence that joined them, and the documents; coverage, AI share and skew are those of the union of the members on the test sample, and weak means the representative does not replicate on test.</Note>
      {!clusters ? <p className="text-muted-foreground">Loading canonical artifacts.</p> :
        <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <DataTable columns={columns} data={data} pageSize={40} sorting={[{ id: "score", desc: true }]} rowId={(r) => String(r.id)} selected={openCl === null ? null : String(openCl)}
            onRowClick={(r) => { setOpenCl(r.id); select(ix[r.rep]) }} empty="No canonical artifacts match. Raise the top K or clear the filters." />
          <div className="flex min-w-0 flex-col gap-5">
            {open ? <><Panel cl={open} /><Detail /></> : <aside className="border p-4 text-center text-muted-foreground">Select a canonical artifact to see its members, the evidence that joined them, and documents that do and do not fire.</aside>}
          </div>
        </div>}
    </div>
  )
}
