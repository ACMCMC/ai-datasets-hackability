import { useEffect, useState } from "react"
import { load } from "@/lib/data"

// row `index` of the sharded file set `dir` (rows are `size` per file); null while it loads or when no row is chosen
export function useShard<T>(dir: string, index: number | null, size: number): T | null {
  const [row, setRow] = useState<{ dir: string; index: number; value: T } | null>(null)
  useEffect(() => {
    if (index === null) return
    let live = true
    load<T[]>(`${dir}/${Math.floor(index / size)}`).then((rows) => live && setRow({ dir, index, value: rows[index % size] })).catch(() => {})
    return () => { live = false }
  }, [dir, index, size])
  return row && row.dir === dir && row.index === index ? row.value : null
}
