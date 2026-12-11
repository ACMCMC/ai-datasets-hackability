import { useEffect, useRef, useState } from "react"
import { Num } from "@/components/Stat"

type Props = { members: string[]; jaccard: number[]; canonical: string; block: (id: string) => number; name: (id: string) => string; onOpen: (id: string) => void }
const LOW = [238, 241, 244], HIGH = [0, 122, 204]  // overlap 0 to 1, from light grey to the brand blue

// The Jaccard overlap of every pair of members of a group, in the order of an average-linkage tree so that similar artifacts sit together. The canonical artifact has a line through its row and column; thin lines separate the variant groups a type group is made of.
export function Heatmap({ members, jaccard, canonical, block, name, onOpen }: Props) {
  const box = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null), [side, setSide] = useState(480), [cell, setCell] = useState<[number, number] | null>(null)
  const n = members.length
  useEffect(() => {
    const el = box.current!, fit = () => setSide(Math.max(240, Math.min(640, el.clientWidth)))
    fit(); const ro = new ResizeObserver(fit); ro.observe(el)
    return () => ro.disconnect()
  }, [])
  useEffect(() => {
    const c = cv.current!, ctx = c.getContext("2d")!, dpr = window.devicePixelRatio || 1, k = side / n, ink = getComputedStyle(c).color
    c.width = side * dpr; c.height = side * dpr; ctx.scale(dpr, dpr)
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const v = jaccard[i * n + j] / 100
      ctx.fillStyle = `rgb(${LOW.map((l, q) => Math.round(l + (HIGH[q] - l) * v)).join(",")})`
      ctx.fillRect(j * k, i * k, k + 0.5, k + 0.5)
    }
    ctx.strokeStyle = ink; ctx.lineWidth = 0.5
    for (let i = 1; i < n; i++) if (block(members[i]) !== block(members[i - 1])) { ctx.beginPath(); ctx.moveTo(i * k, 0); ctx.lineTo(i * k, side); ctx.moveTo(0, i * k); ctx.lineTo(side, i * k); ctx.stroke() }
    const c0 = members.indexOf(canonical); ctx.lineWidth = 1.5
    ctx.beginPath(); ctx.moveTo((c0 + 0.5) * k, 0); ctx.lineTo((c0 + 0.5) * k, side); ctx.moveTo(0, (c0 + 0.5) * k); ctx.lineTo(side, (c0 + 0.5) * k); ctx.stroke()
  }, [members, jaccard, canonical, side, n, block])
  const at = (e: React.MouseEvent) => { const r = e.currentTarget.getBoundingClientRect(), k = side / n; return [Math.min(n - 1, Math.floor((e.clientY - r.top) / k)), Math.min(n - 1, Math.floor((e.clientX - r.left) / k))] as [number, number] }
  return (
    <div ref={box} className="flex w-full flex-col gap-2">
      <canvas ref={cv} style={{ width: side, height: side, cursor: "pointer" }} className="border text-foreground" role="img" aria-label="Overlap of the documents matched by every pair of artifacts in the group"
        onMouseMove={(e) => setCell(at(e))} onMouseLeave={() => setCell(null)} onClick={(e) => onOpen(members[at(e)[0]])} />
      <p className="min-h-10 text-sm" aria-live="polite">{cell ? <><Num>{jaccard[cell[0] * n + cell[1]] / 100}</Num> overlap, {name(members[cell[0]])} and {name(members[cell[1]])}</> : <span className="text-muted-foreground">Hover a cell for the overlap of two artifacts.</span>}</p>
    </div>
  )
}
