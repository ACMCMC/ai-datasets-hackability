import { RiFilterLine, RiRestartLine } from "@remixicon/react"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Pick } from "@/components/Pick"
import { useApp } from "@/lib/filters"

const JUDGES = [["all", "All"], ["1", "Artifact"], ["2", "Not artifact"], ["3", "Disagreed"], ["0", "Not judged"]]

export function Controls() {
  const { D, f, set, reset } = useApp()
  const strata = [{ value: "all", label: "All strata" }, ...D.strata.map((s, k) => ({ value: String(k), label: s.name }))]
  return (
    <section aria-label="Filters" className="grid grid-cols-[repeat(auto-fit,minmax(14rem,1fr))] gap-4 border bg-muted p-4">
      <Pick id="stratum" label="Dominant stratum" value={f.stratum} onChange={(v) => set({ stratum: v })} options={strata} />
      <div className="flex flex-col gap-1.5"><Label className="font-mono text-xs text-muted-foreground">Judge tag</Label>
        <ToggleGroup value={[f.judge]} onValueChange={(v) => v.length && set({ judge: String(v[0]) })} variant="outline" size="sm" spacing={0} className="flex-wrap">
          {JUDGES.map(([k, t]) => <ToggleGroupItem key={k} value={k}>{t}</ToggleGroupItem>)}
        </ToggleGroup></div>
      <div className="flex flex-col gap-1.5"><Label className="font-mono text-xs text-muted-foreground">Source</Label>
        <ToggleGroup value={[f.source]} onValueChange={(v) => v.length && set({ source: String(v[0]) })} variant="outline" size="sm" spacing={0} className="flex-wrap">
          {[["all", "All"], ["0", "DetectorScope features"], ["1", "Shared substrings"]].map(([k, t]) => <ToggleGroupItem key={k} value={k}>{t}</ToggleGroupItem>)}
        </ToggleGroup></div>
      <div className="flex flex-col gap-2"><Label className="font-mono text-xs text-muted-foreground">Best by score counted as artifacts (top K) <b className="ml-1 text-foreground">{f.topK}</b></Label>
        <Slider min={10} max={3000} step={10} value={[f.topK]} onValueChange={(v) => set({ topK: Array.isArray(v) ? v[0] : v })} aria-label="Top K" /></div>
      <div className="flex flex-col gap-1.5"><Label className="font-mono text-xs text-muted-foreground">Show</Label>
        <div className="flex gap-2">
          <Button variant={f.onlyArt ? "default" : "outline"} onClick={() => set({ onlyArt: !f.onlyArt })} aria-pressed={f.onlyArt}><RiFilterLine />Artifacts only</Button>
          <Button variant="outline" onClick={reset}><RiRestartLine />Reset</Button>
        </div></div>
    </section>
  )
}
