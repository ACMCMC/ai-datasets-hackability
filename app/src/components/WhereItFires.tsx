import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { fmt, wilson, type Overview, type Where } from "@/lib/data"
import { useShard } from "@/lib/useShard"

const mix = (token: string, bin: number, bins: number) => `color-mix(in srgb, var(${token}) ${Math.round(25 + (75 * bin) / (bins - 1))}%, var(--background))`

// The strata where a feature fires most. Bar length is the share of a stratum's val documents where it fires, with the 95% Wilson confidence interval as a thin line. Each bar is made of its firing documents, human first and then AI, and a darker shade means a stronger activation.
export function WhereItFires({ O, idx, compact = false }: { O: Overview; idx: number; compact?: boolean }) {
  const w = useShard<Where>("strata", idx, O.shard)
  if (!w) return <Note>Loading.</Note>
  const rows = w.strata.map(([t, k, human, ai]) => ({ t, k, human, ai, n: O.strata.docs[t], ci: wilson(k, O.strata.docs[t]) })), scale = Math.max(...rows.map((r) => r.ci[1]))
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="flex items-center gap-1.5"><i className="inline-block size-2.5 bg-human" />Human</span><span className="flex items-center gap-1.5"><i className="inline-block size-2.5 bg-ai" />AI</span>
        <span>Darker is a stronger activation, on a log scale ({w.range[0]} to {w.range[1]})</span>
      </div>
      {rows.map((r) => (
        <div key={r.t} className={`grid items-center gap-2 text-xs ${compact ? "grid-cols-[minmax(5rem,8rem)_1fr_3rem]" : "grid-cols-[minmax(7rem,11rem)_1fr_10rem]"}`}>
          <span className="truncate font-mono" title={O.strata.names[r.t]}>{O.strata.names[r.t]}</span>
          <span className="relative flex h-3 items-center">
            <span className="flex h-3" style={{ width: `${(100 * r.k) / r.n / scale}%` }}>
              {([["--human", r.human], ["--ai", r.ai]] as [string, [number, number][]][]).flatMap(([token, bins]) => bins.map(([b, c]) => <i key={token + b} className="h-full" style={{ flexGrow: c, flexBasis: 0, background: mix(token, b, w.bins) }} />))}
            </span>
            <i className="absolute h-px bg-foreground" style={{ left: `${(100 * r.ci[0]) / scale}%`, width: `${(100 * (r.ci[1] - r.ci[0])) / scale}%` }} />
          </span>
          <Num className="text-right">{compact ? `${((100 * r.k) / r.n).toFixed(1)}%` : `${fmt(r.k)} of ${fmt(r.n)} (${((100 * r.k) / r.n).toFixed(1)}%)`}</Num>
        </div>))}
      <Note>{fmt(w.n)} firing documents in all.</Note>
    </div>
  )
}
