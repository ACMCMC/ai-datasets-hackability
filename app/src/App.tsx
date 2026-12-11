import { useEffect, useMemo, useState } from "react"
import { motion } from "motion/react"
import { RiMoonLine, RiSunLine } from "@remixicon/react"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Artifacts } from "@/tabs/Artifacts"
import { Contamination } from "@/tabs/Contamination"
import { Features } from "@/tabs/Features"
import { Groups } from "@/tabs/Groups"
import { Overview } from "@/tabs/Overview"
import { SkewPlot } from "@/tabs/SkewPlot"
import { fmt, load, type Data, type Overview as O } from "@/lib/data"

function Shell({ D, O }: { D: Data; O: O }) {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark")), [tab, setTab] = useState("overview"), [sel, setSel] = useState<string | null>(null), [q, setQ] = useState("")
  useEffect(() => { document.documentElement.classList.toggle("dark", dark) }, [dark])
  const byId = useMemo(() => new Map(D.artifacts.map((a) => [a.id, a])), [D])
  const byKey = useMemo(() => new Map(D.artifacts.map((a) => [`${a.layer}.${a.feature}`, a])), [D])
  const point = useMemo(() => new Map(O.points.layer.map((l, i) => [`${l}.${O.points.feature[i]}`, i])), [O])
  const [reasons, setReasons] = useState<string[] | null>(null)
  useEffect(() => { load<string[]>("reasons").then(setReasons).catch(() => setReasons([])) }, [])
  const open = (id: string) => { setSel(id); setTab("artifacts") }
    const items: [string, string][] = [
    [fmt(O.stages.stage1.artifacts), "shortlisted features"],
    [fmt(D.artifacts.length), "artifacts"],
    [fmt(D.groups.variant.length), "canonical artifacts"],
    [O.stages.validation.f1[1].toFixed(2), `median test F1 of the canonical artifacts (${O.stages.validation.artifacts} validated)`],
  ]
  return (
    <motion.main initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }} className="mx-auto flex flex-col gap-5 px-4 py-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-2"><h1 className="text-2xl font-semibold">Artifact explorer</h1>
          <p className="text-sm text-muted-foreground">These are features of a sparse autoencoder (SAE) on a Gemma-2-2b detector that a judge model shortlisted as possible generation artifacts. A second model keeps the ones that are artifacts and gives each a description, likely causes, and a regular expression. Artifacts that match the same documents are grouped, and one member of each group is the canonical artifact.</p></div>
        <Button variant="outline" onClick={() => setDark(!dark)}>{dark ? <RiSunLine /> : <RiMoonLine />}Theme</Button>
      </header>
      <section className="flex flex-wrap items-baseline gap-x-10 gap-y-3">{items.map(([n, t]) => <div key={t}><div className="font-mono text-2xl font-medium tabular-nums">{n}</div><div className="text-sm text-muted-foreground">{t}</div></div>)}</section>
      <Tabs value={tab} onValueChange={(v) => setTab(String(v))}>
        <div className="overflow-x-auto"><TabsList variant="line"><TabsTrigger value="overview">Stages</TabsTrigger><TabsTrigger value="plot">Skew and concentration</TabsTrigger><TabsTrigger value="features">All features</TabsTrigger><TabsTrigger value="contamination">Contamination</TabsTrigger><TabsTrigger value="groups">Canonical artifacts</TabsTrigger><TabsTrigger value="artifacts">All artifacts</TabsTrigger></TabsList></div>
        <TabsContent value="overview"><Overview D={D} O={O} /></TabsContent>
        <TabsContent value="plot"><SkewPlot D={D} O={O} byKey={byKey} reasons={reasons} open={open} /></TabsContent>
        <TabsContent value="features"><Features D={D} O={O} byKey={byKey} reasons={reasons} open={open} /></TabsContent>
        <TabsContent value="contamination"><Contamination byId={byId} open={open} /></TabsContent>
        <TabsContent value="groups"><Groups D={D} byId={byId} open={open} /></TabsContent>
        <TabsContent value="artifacts"><Artifacts D={D} O={O} byId={byId} point={point} reasons={reasons} sel={sel} select={setSel} q={q} setQ={setQ} /></TabsContent>
      </Tabs>
    </motion.main>
  )
}

export default function App() {
  const [D, setD] = useState<[Data, O] | null>(null), [err, setErr] = useState("")
  useEffect(() => { Promise.all([load<Data>("artifacts"), load<O>("overview")]).then(setD).catch((e) => setErr(String(e?.message ?? e))) }, [])
  if (err) return <p className="p-6 text-destructive">The data could not be loaded ({err}). Reload the page to try again.</p>
  return D ? <Shell D={D[0]} O={D[1]} /> : <p className="p-6 text-muted-foreground">Loading the artifacts.</p>
}
