import { useEffect, useState } from "react"
import { RiNodeTree } from "@remixicon/react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { Legend } from "@/components/Legend"
import { Note, Marked } from "@/components/Text"
import { Def } from "@/components/Def"
import { DEFS } from "@/lib/defs"
import { Num } from "@/components/Stat"
import { useApp } from "@/lib/filters"
import { JUDGE, KIND, SRC, f2, fmt, load, loadDoc, withPct, type Acts, type Example } from "@/lib/data"

const GROUPS: [number, number, string][] = [[0, 0, "Fires, human documents"], [0, 1, "Fires, AI documents"], [1, 0, "Does not fire, human documents"], [1, 1, "Does not fire, AI documents"]]

function Doc({ ex, id }: { ex: Example; id: number }) {
  const { D } = useApp()
  const [doc, setDoc] = useState<[number, number, string] | null | undefined>(undefined)
  useEffect(() => { loadDoc(id).then(setDoc).catch(() => setDoc(null)) }, [id])
  if (doc === undefined) return <div className="p-3 text-sm text-muted-foreground">Loading document.</div>
  if (!doc) return <div className="p-3 text-sm text-muted-foreground">The document could not be loaded.</div>
  const [label, stratum, text] = doc
  return (
    <div className="flex flex-col gap-2 border-t bg-muted p-3">
      <div className="flex flex-wrap gap-1.5"><Badge className={label ? "bg-ai text-background" : "bg-human text-background"}>{label ? "AI" : "human"}</Badge>
        <Badge variant="outline">{D.strata[stratum].name}</Badge><Badge variant="outline">{fmt(text.length)} characters</Badge></div>
      <div className="max-h-96 overflow-y-auto whitespace-pre-wrap break-words font-mono text-xs leading-relaxed"><Marked text={text} spans={ex[5] >= 0 && ex[6] > ex[5] ? [[ex[5], ex[6]]] : []} /></div>
    </div>
  )
}

function ExList({ list, role, j, lab }: { list: Example[]; role: number; j: number; lab: number }) {
  const [open, setOpen] = useState<number | null>(null)
  const items = list.map((e, n) => [e, n] as const).filter(([e]) => e[1] === role && e[2] === j && e[3] === lab)
  if (!items.length) return <span className="text-sm text-muted-foreground">None.</span>
  return (
    <div className="flex flex-col border">
      {items.map(([e, n]) => {
        const [d, r, , , act, , , excerpt, a, b] = e
        return (
          <div key={n} className="border-b last:border-b-0">
            <button type="button" aria-expanded={open === n} onClick={() => setOpen(open === n ? null : n)}
              className="grid w-full grid-cols-[minmax(0,1fr)_auto] gap-3 p-2 text-left font-mono text-xs leading-relaxed transition-colors hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring">
              <span className="whitespace-pre-wrap break-words">{r === 0 && a >= 0 ? <>{a > 0 ? "..." : ""}<Marked text={excerpt} spans={[[a, b]]} />...</> : <>{excerpt}{excerpt.length >= 240 ? "..." : ""}</>}</span>
              <span className="whitespace-nowrap text-muted-foreground">{r === 0 ? `act ${act.toFixed(1)}` : ""}</span>
            </button>
            {open === n && <Doc ex={e} id={d} />}
          </div>
        )
      })}
    </div>
  )
}

export function Detail() {
  const { D, sk, skT, score, rank, art, rep, f, sel, setTab, setOpenCl, clusters } = useApp()
  const [EX, setEX] = useState<Record<string, Example[]> | null>(null)
  const [ACT, setACT] = useState<Record<string, Acts> | null>(null)
  const [RS, setRS] = useState<Record<string, string[]>>({})
  useEffect(() => { load<Record<string, string[]>>("substr_reasons").then(setRS).catch(() => {}) }, [])
  useEffect(() => { load<Record<string, Acts>>("activations").then(setACT).catch(() => setACT({})) }, [])
  useEffect(() => { load<Record<string, Example[]>>("examples").then(setEX).catch(() => setEX({})) }, [])
  if (sel === null) return <aside className="border p-4 text-center text-muted-foreground">Select a concept to see its description, where it fires, and documents that do and do not activate it.</aside>
  const c = D.cols, i = sel, st = D.strata[c.stratum[i]], ok = !!art[i]
  const why: string[] = []
  const lb = Math.abs(sk[i]) - 1.645 * 0.5 / Math.sqrt(Math.max(c.n_in_val[i], 1)), pen = Math.max(0, c.out_val[i])
  if (c.src[i] === 1 && c.judge[i] === 2) why.push("The judge tagged it not an artifact.")
  else if (c.src[i] === 0 && !(c.kind[i] === 1 || c.kind[i] === 2)) why.push(`The judge called it ${KIND[c.kind[i]] ?? "unclassified"}, not a template or format.`)
  else if (rank[i] > f.topK) why.push(`Ranked ${fmt(rank[i])}, outside the top ${fmt(f.topK)}.`)
  if (c.n_in_val[i] === 0) why.push("It never fires in a val document of its stratum.")
  const fire = D.fire_test[i], ai = D.ai_test[i]
  const top = fire.map((v, t) => [v, t] as const).filter(([v]) => v > 0).sort((a, b) => b[0] - a[0]).slice(0, 10), mx = top[0]?.[0] || 1
  const cl = clusters?.find((x) => x.id === c.cluster[i])
  const list = EX?.[String(c.id[i])]
  const rows: [React.ReactNode, string][] = [
    ["Firing documents", withPct(c.n_in_test[i], st.n_test)],
    ["AI share of them", c.n_in_test[i] ? c.ai_test[i].toFixed(2) : "n/a"],
    ["Stratum AI share", c.base_test[i].toFixed(2)],
    [<Def key="i" tip={DEFS.inside}>Skew inside</Def>, c.n_in_test[i] ? f2(skT[i]) : "n/a"],
    [<Def key="e" tip={DEFS.elsewhere}>Skew elsewhere</Def>, `${f2(c.out_test[i])} (n ${fmt(c.nout_test[i])})`],
  ]
  return (
    <aside className="flex min-w-0 flex-col gap-5 border p-4 xl:sticky xl:top-3 xl:max-h-[calc(100vh-1.5rem)] xl:overflow-y-auto" aria-label="Concept detail">
      <div className="flex flex-col gap-2">
        <h2 className="text-base font-semibold">{c.src[i] === 1 ? "Shared substring" : "Concept"} <span className="font-mono text-spot">{c.id[i]}</span></h2>
        <p className={c.src[i] === 1 ? "whitespace-pre-wrap break-all font-mono text-sm" : "text-sm"}>{c.src[i] === 1 ? JSON.stringify(c.desc[i]) : (c.desc[i] || "No description.")}</p>
        <div className="flex flex-wrap gap-1.5">
          <Badge variant="outline">{SRC[c.src[i]]}</Badge>
          {c.src[i] === 1 && <Badge variant="outline">{JUDGE[c.judge[i]]}</Badge>}
          {c.look[i] === 2 && <Badge variant="outline" title="Rejected by the first judge, admitted by the second look">second look</Badge>}
          {!c.quotes_ok[i] && <Badge variant="outline" className="border-warn text-warn">quote not in snippets</Badge>}
          {c.fidelity[i] >= 0 && <Badge variant="outline" className={c.fidelity[i] < 0.7 ? "border-warn text-warn" : ""}>description check {c.fidelity[i].toFixed(2)}</Badge>}
        </div>
      </div>
      <div className={`flex flex-col gap-1.5 border bg-muted p-3 text-sm ${ok ? "border-success" : ""}`}>
        <strong>{ok ? `Artifact: rank ${fmt(rank[i])}, within the top ${fmt(f.topK)} (selected on val)` : "Not among the artifacts (val)"}</strong>
        {ok ? <span className="text-muted-foreground">Score {score[i].toFixed(3)}: lower bound of the skew inside {lb.toFixed(3)} minus the skew elsewhere {pen.toFixed(3)}. {c.src[i] === 0 ? `The judge called it a ${KIND[c.kind[i]]}.` : `Judge: ${JUDGE[c.judge[i]]}.`}
          {rep[i] ? ` It replicates on test (same direction, skew of at least ${D.defaults.min_skew.toFixed(2)}).` : <span className="text-warn"> It does not replicate on test ({c.n_in_test[i] ? `test skew ${f2(skT[i])}` : "no test documents fire"}).</span>}</span>
          : <ul className="list-disc pl-5 text-muted-foreground">{why.map((t) => <li key={t}>{t}</li>)}</ul>}
      </div>
      {c.src[i] === 1 && RS[String(c.id[i])] && <div className="flex flex-col gap-1.5 border bg-muted p-3 text-sm"><strong>Judge reasons, two passes</strong>{RS[String(c.id[i])].map((t, n) => <span key={n} className="text-muted-foreground">{t}</span>)}</div>}
      {cl && <div className="flex flex-col gap-2 border bg-muted p-3 text-sm"><strong>Part of a canonical artifact</strong>
        <span>{cl.name} ({cl.n} latent{cl.n > 1 ? "s" : ""}, type: {cl.type}).</span>
        <div><Button variant="outline" onClick={() => { setOpenCl(cl.id); setTab("clusters") }}><RiNodeTree />Show canonical artifact</Button></div></div>}
      <div className="grid grid-cols-[auto_minmax(0,1fr)] border text-sm">
        <div className="col-span-2 bg-muted p-2 font-mono text-xs uppercase text-muted-foreground">{st.name}, test documents</div>
        {rows.map(([k, a], n) => <div key={n} className="contents"><div className="border-t p-2 text-muted-foreground">{k}</div><Num className="border-t p-2">{a}</Num></div>)}
      </div>
      <Separator />
      <div className="flex flex-col gap-3">
        <h2 className="text-base font-semibold">Compare documents</h2>
        <Note>Test documents of {st.name}. The highlight marks where the concept fires most. Select a row to read the document.</Note>
        {!list ? <p className="text-sm text-muted-foreground">{EX ? "Example documents are included for concepts with a skew of at least 0.20." : "Loading examples."}</p>
          : <div className="flex flex-col gap-4">{GROUPS.map(([role, lab, title]) => (
            <div key={title} className="flex flex-col gap-1.5">
              <h3 className="flex items-center gap-2 font-mono text-xs uppercase tracking-wide text-muted-foreground"><Badge className={lab ? "bg-ai text-background" : "bg-human text-background"}>{lab ? "AI" : "human"}</Badge>{title}</h3>
              <ExList list={list} role={role} j={1} lab={lab} /></div>))}</div>}
      </div>
      <Separator />
      <div className="flex flex-col gap-2"><h2 className="text-base font-semibold">Where it fires</h2>
        <Legend items={[["var(--human)", "Human documents"], ["var(--ai)", "AI documents"]]} />
        <Note>Each slice is one firing document. Opacity is its activation, scaled between the concept's minimum and maximum over all documents of all strata.</Note>
        {top.length ? top.map(([v, t]) => {
          const ac = ACT?.[String(c.id[i])], bar = ac?.bars.find((b) => b[0] === t), lo = ac?.lo ?? 0, span = Math.max(1e-6, (ac?.hi ?? 1) - lo)
          const nAi = ai[t], nHu = v - ai[t]
          const group = (acts: number[] | undefined, n: number, color: string, label: string) => (
            <span className="flex" style={{ flexGrow: n, flexBasis: 0 }}>
              {acts ? acts.map((a, k) => <i key={k} title={`${label}, activation ${a}`} className="h-full flex-1" style={{ background: color, opacity: 0.15 + 0.85 * (a - lo) / span }} />)
                : <i className="h-full flex-1" style={{ background: color }} />}
            </span>)
          return (
            <div key={t} className="grid grid-cols-[minmax(7rem,11rem)_1fr_7rem] items-center gap-2 text-xs">
              <span className="truncate font-mono" title={D.strata[t].name}>{D.strata[t].name}</span>
              <span className="flex h-3" style={{ width: `${(v / mx) * 100}%` }}>{group(bar?.[1], nHu, "var(--human)", "human")}{group(bar?.[2], nAi, "var(--ai)", "AI")}</span>
              <Num className="text-right">{withPct(v, D.strata[t].n_test)}</Num></div>)
        }) : <span className="text-sm text-muted-foreground">Never fires.</span>}
      </div>
    </aside>
  )
}
