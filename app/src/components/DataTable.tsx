import { Fragment, useState, type ReactNode } from "react"
import { flexRender, getCoreRowModel, getPaginationRowModel, getSortedRowModel, useReactTable, type ColumnDef, type SortingState } from "@tanstack/react-table"
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Def } from "@/components/Def"
import { fmt } from "@/lib/data"

type Props<T> = {
  columns: ColumnDef<T, any>[]; data: T[]; sorting?: SortingState; pageSize?: number
  rowId?: (r: T) => string; selected?: string | null; onRowClick?: (r: T) => void; expanded?: (r: T) => ReactNode; empty?: string
}

// A sortable data table: click a header to sort, click again to reverse, a third time to clear.
export function DataTable<T>({ columns, data, sorting: initial = [], pageSize, rowId, selected, onRowClick, expanded, empty = "No rows." }: Props<T>) {
  const [sorting, setSorting] = useState<SortingState>(initial)
  const t = useReactTable({
    data, columns, state: { sorting }, onSortingChange: setSorting, getRowId: rowId ? (r) => rowId(r) : undefined,
    getCoreRowModel: getCoreRowModel(), getSortedRowModel: getSortedRowModel(), sortDescFirst: true,
    ...(pageSize ? { getPaginationRowModel: getPaginationRowModel(), initialState: { pagination: { pageSize } } } : {}),
  })
  const rows = t.getRowModel().rows, p = t.getState().pagination
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div className="overflow-x-auto border">
        <Table>
          <TableHeader>{t.getHeaderGroups().map((g) => (
            <TableRow key={g.id}>{g.headers.map((h) => {
              const dir = h.column.getIsSorted(), right = (h.column.columnDef.meta as { right?: boolean } | undefined)?.right, tip = (h.column.columnDef.meta as { tip?: string } | undefined)?.tip
              return (
                <TableHead key={h.id} aria-sort={dir === "asc" ? "ascending" : dir === "desc" ? "descending" : "none"} className={`font-mono text-xs uppercase ${right ? "text-right" : ""}`}>
                  {h.column.getCanSort()
                    ? <button type="button" onClick={h.column.getToggleSortingHandler()} className={`inline-flex items-center gap-1 uppercase hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring ${right ? "flex-row-reverse" : ""}`}>
                      {tip ? <Def tip={tip}>{flexRender(h.column.columnDef.header, h.getContext())}</Def> : flexRender(h.column.columnDef.header, h.getContext())}
                      {dir === "asc" ? <ArrowUp className="size-3" /> : dir === "desc" ? <ArrowDown className="size-3" /> : <ArrowUpDown className="size-3 opacity-40" />}
                    </button>
                    : flexRender(h.column.columnDef.header, h.getContext())}
                </TableHead>)
            })}</TableRow>))}
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <Fragment key={r.id}>
                <TableRow tabIndex={onRowClick ? 0 : undefined} data-state={selected === r.id ? "selected" : undefined} className={`align-top ${onRowClick ? "cursor-pointer" : ""}`}
                  onClick={() => onRowClick?.(r.original)} onKeyDown={(e) => onRowClick && (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onRowClick(r.original))}>
                  {r.getVisibleCells().map((c) => (
                    <TableCell key={c.id} className={`whitespace-normal ${(c.column.columnDef.meta as { right?: boolean } | undefined)?.right ? "text-right" : ""}`}>{flexRender(c.column.columnDef.cell, c.getContext())}</TableCell>))}
                </TableRow>
                {expanded?.(r.original)}
              </Fragment>))}
            {!rows.length && <TableRow><TableCell colSpan={columns.length} className="py-8 text-center text-muted-foreground">{empty}</TableCell></TableRow>}
          </TableBody>
        </Table>
      </div>
      {pageSize ? (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="font-mono text-sm tabular-nums text-muted-foreground">{rows.length ? `${p.pageIndex * p.pageSize + 1}-${Math.min(data.length, (p.pageIndex + 1) * p.pageSize)} of ${fmt(data.length)} (page ${p.pageIndex + 1} of ${t.getPageCount()})` : "0 results"}</span>
          <div className="flex gap-2">
            <Button variant="outline" disabled={!t.getCanPreviousPage()} onClick={() => t.previousPage()}><ChevronLeft />Previous</Button>
            <Button variant="outline" disabled={!t.getCanNextPage()} onClick={() => t.nextPage()}>Next<ChevronRight /></Button>
          </div>
        </div>) : null}
    </div>
  )
}

export const num = { meta: { right: true } } as const
export const numTip = (tip: string) => ({ meta: { right: true, tip } })
