import { useEffect, useState } from "react"
import { motion } from "motion/react"
import { RiMoonLine, RiSunLine } from "@remixicon/react"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Summary } from "@/components/Summary"
import { Concepts } from "@/tabs/Concepts"
import { Clusters } from "@/tabs/Clusters"
import { Strata } from "@/tabs/Strata"
import { SkewMap } from "@/tabs/SkewMap"
import { Removal } from "@/tabs/Removal"
import { Detectors } from "@/tabs/Detectors"
import { WhyTab } from "@/tabs/Why"
import { Interpretable } from "@/tabs/Interpretable"
import { Provider, useApp } from "@/lib/filters"
import { FULL, load, type Concepts as Data } from "@/lib/data"

const TABS: [string, string][] = [["concepts", "Concepts"], ["clusters", "Canonical artifacts"], ["strata", "Strata"], ["map", "Skew map"], ...(FULL ? [["removal", "Removal examples"], ["detectors", "Detectors"], ["why", "Training ablation"], ["interp", "Interpretable detector"]] as [string, string][] : [])]

function Shell() {
  const { tab, setTab } = useApp()
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"))
  useEffect(() => { document.documentElement.classList.toggle("dark", dark) }, [dark])
  return (
    <motion.main initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }} className="mx-auto flex flex-col gap-5 px-4 py-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-2"><h1 className="text-2xl font-semibold">Artifact explorer</h1>
          <p className="text-sm text-muted-foreground">Concepts come from two detectors that are ranked together: a sparse autoencoder (SAE) trained on 16-token cells of the train documents, and shared substrings, the repeated strings of any length found with a suffix array in the documents of one dataset and domain. A concept's score, computed on val only, is the lower 95% bound of its skew between AI and human inside its stratum minus its skew in unrelated strata. The best K by score are the artifacts; test is held-out evidence.{FULL && " The last tab is a separate analysis: an interpretable detector built with the DetectorScope library on the same documents."}</p></div>
        <Button variant="outline" onClick={() => setDark(!dark)}>{dark ? <RiSunLine /> : <RiMoonLine />}Theme</Button>
      </header>
      <Summary />
      <Tabs value={tab} onValueChange={(v) => setTab(String(v))}>
        <div className="overflow-x-auto"><TabsList variant="line">{TABS.map(([v, t]) => <TabsTrigger key={v} value={v}>{t}</TabsTrigger>)}</TabsList></div>
        <TabsContent value="concepts"><Concepts /></TabsContent>
        <TabsContent value="clusters"><Clusters /></TabsContent>
        <TabsContent value="strata"><Strata /></TabsContent>
        <TabsContent value="map"><SkewMap /></TabsContent>
        {FULL && <><TabsContent value="removal"><Removal /></TabsContent>
        <TabsContent value="detectors"><Detectors /></TabsContent>
        <TabsContent value="why"><WhyTab /></TabsContent>
        <TabsContent value="interp"><Interpretable /></TabsContent></>}
      </Tabs>
    </motion.main>
  )
}

export default function App() {
  const [D, setD] = useState<Data | null>(null), [err, setErr] = useState("")
  useEffect(() => { load<Data>("concepts").then(setD).catch((e) => setErr(String(e?.message ?? e))) }, [])
  if (err) return <p className="p-6 text-destructive">The concept data could not be loaded ({err}). Reload the page to try again.</p>
  if (!D) return <p className="p-6 text-muted-foreground">Loading concept statistics.</p>
  return <Provider D={D}><Shell /></Provider>
}
