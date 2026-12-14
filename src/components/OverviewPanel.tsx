import { ArrowRight, Download, FileText, Layers, ShieldCheck, Sliders } from 'lucide-react';
import { formatByteSize, formatHexOffset, formatParamCount } from '../lib/numeric';
import type { ParsedModel } from '../lib/types';

export type WorkspaceTab = 'overview' | 'metadata' | 'tensors' | 'structure' | 'cli';

interface OverviewPanelProps {
  model: ParsedModel;
  onNavigate: (tab: WorkspaceTab) => void;
  onExportDump: (asJson: boolean) => void;
}

const REGION_BAR_COLORS: Record<string, string> = {
  magic: 'bg-slate-800',
  header: 'bg-blue-600',
  padding: 'bg-amber-500',
  tensors: 'bg-slate-300',
  archive: 'bg-slate-400',
};

export function OverviewPanel({ model, onNavigate, onExportDump }: OverviewPanelProps) {
  const dtypeRows = Object.entries(model.dtypeBreakdown).sort((a, b) => b[1] - a[1]);
  const keyMetadataPreview = model.metadata.filter((m) => !Array.isArray(m.value)).slice(0, 12);

  const structureLabel =
    model.format === 'gguf'
      ? 'Tokenizer Vocabulary'
      : model.format === 'onnx'
        ? 'Computation Graph'
        : model.format === 'pytorch-bin'
          ? 'Safe Pickle Disassembly'
          : 'Raw JSON Header';

  return (
    <div className="space-y-8">
      {/* Header summary */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between border-b border-slate-200 pb-6">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 mb-1.5">
            <span className="font-medium text-slate-700">{model.formatLabel}</span>
            <span aria-hidden="true">·</span>
            <span>Version {model.version}</span>
            <span aria-hidden="true">·</span>
            <span>Zero-copy header read</span>
            {model.editableMetadata ? (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-emerald-700 font-medium">Non-destructive editing supported</span>
              </>
            ) : (
              <>
                <span aria-hidden="true">·</span>
                <span>Read-only safe inspection</span>
              </>
            )}
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 truncate">{model.fileName}</h1>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onExportDump(false)}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <FileText className="w-4 h-4 text-slate-500" aria-hidden="true" />
            Dump Text
          </button>
          <button
            type="button"
            onClick={() => onExportDump(true)}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
            Export JSON
          </button>
        </div>
      </div>

      {/* Primary KPI Strip */}
      <section aria-label="Model Summary Metrics">
        <dl className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-slate-200 border border-slate-200 rounded-xl overflow-hidden">
          <div className="p-4 sm:p-5 bg-white">
            <dt className="text-xs font-medium text-slate-500">Total Parameters</dt>
            <dd className="mt-1.5 text-xl sm:text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {formatParamCount(model.totalParams)}
            </dd>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {model.totalParams.toLocaleString('en-US')} exact weights
            </p>
          </div>
          <div className="p-4 sm:p-5 bg-white">
            <dt className="text-xs font-medium text-slate-500">File Size</dt>
            <dd className="mt-1.5 text-xl sm:text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {formatByteSize(model.fileSize)}
            </dd>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {model.fileSize.toLocaleString('en-US')} bytes on disk
            </p>
          </div>
          <div className="p-4 sm:p-5 bg-white">
            <dt className="text-xs font-medium text-slate-500">Header / Data Offset</dt>
            <dd className="mt-1.5 text-xl sm:text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {formatByteSize(model.headerLength)}
            </dd>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              Payload @ {formatHexOffset(model.dataStart)}
              {model.alignment ? ` (${model.alignment}B align)` : ''}
            </p>
          </div>
          <div className="p-4 sm:p-5 bg-white">
            <dt className="text-xs font-medium text-slate-500">Tensors & Metadata</dt>
            <dd className="mt-1.5 text-xl sm:text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {model.tensors.length.toLocaleString('en-US')}
            </dd>
            <p className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {model.metadata.length.toLocaleString('en-US')} metadata entries
            </p>
          </div>
        </dl>
      </section>

      {/* Binary File Anatomy / Byte Regions */}
      <section className="bg-white border border-slate-200 rounded-xl p-4 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Binary File Anatomy</h2>
            <p className="text-sm text-slate-600">
              Exact byte ranges parsed from the file header without loading tensor payloads into RAM.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            0x00000000 – {formatHexOffset(model.fileSize)}
          </span>
        </div>

        {/* Visual proportional bar */}
        <div className="h-3 w-full rounded-md overflow-hidden flex bg-slate-100 border border-slate-200">
          {model.byteRegions.map((region) => {
            const len = Math.max(0, region.end - region.start);
            const pct = model.fileSize > 0 ? Math.max(2, (len / model.fileSize) * 100) : 25;
            return (
              <div
                key={region.label}
                style={{ width: `${pct}%` }}
                title={`${region.label}: ${formatByteSize(len)} (${formatHexOffset(region.start)} - ${formatHexOffset(region.end)})`}
                className={`${REGION_BAR_COLORS[region.kind] ?? 'bg-slate-400'} h-full border-r border-white last:border-r-0`}
              />
            );
          })}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                <th className="py-2.5 pr-3">Section</th>
                <th className="py-2.5 px-2.5 sm:px-4 text-right whitespace-nowrap">Start Offset</th>
                <th className="py-2.5 px-2.5 sm:px-4 text-right whitespace-nowrap">End Offset</th>
                <th className="py-2.5 pl-2.5 sm:pl-4 text-right whitespace-nowrap">Size</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {model.byteRegions.map((region) => (
                <tr key={region.label} className="hover:bg-slate-50/80">
                  <td className="py-2.5 pr-3 font-medium text-slate-800">{region.label}</td>
                  <td className="py-2.5 px-2.5 sm:px-4 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                    {formatHexOffset(region.start)}
                  </td>
                  <td className="py-2.5 px-2.5 sm:px-4 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                    {formatHexOffset(region.end)}
                  </td>
                  <td className="py-2.5 pl-2.5 sm:pl-4 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                    {formatByteSize(Math.max(0, region.end - region.start))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-Column Detail Split: Dtype Breakdown & Metadata Snapshot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Quantization / Dtype Table */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Precision & Quantization</h2>
            <button
              type="button"
              onClick={() => onNavigate('tensors')}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer whitespace-nowrap"
            >
              Inspect tensors
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
          {dtypeRows.length === 0 ? (
            <p className="text-sm text-slate-500">No tensors declared in this file header.</p>
          ) : (
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                  <th className="py-2 pr-3">Dtype / Quant</th>
                  <th className="py-2 px-3 text-right">Tensors</th>
                  <th className="py-2 pl-3 text-right">Share</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {dtypeRows.map(([dtype, count]) => {
                  const pct = model.tensors.length > 0 ? (count / model.tensors.length) * 100 : 0;
                  return (
                    <tr key={dtype}>
                      <td className="py-2.5 pr-3 font-mono font-medium text-slate-900">{dtype}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">{count}</td>
                      <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-500">
                        {pct.toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}

          {/* Quick Jump Actions */}
          <div className="pt-4 border-t border-slate-200 space-y-2">
            <p className="text-xs font-medium text-slate-500">Direct Inspection Views</p>
            <div className="grid grid-cols-1 gap-2">
              <button
                type="button"
                onClick={() => onNavigate('metadata')}
                className="flex items-center justify-between px-3 py-2.5 text-sm font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-slate-500" aria-hidden="true" />
                  {model.editableMetadata ? 'Edit Metadata & Clone File' : 'Inspect All Metadata Keys'}
                </span>
                <ArrowRight className="w-4 h-4 text-slate-400" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('tensors')}
                className="flex items-center justify-between px-3 py-2.5 text-sm font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2">
                  <Layers className="w-4 h-4 text-slate-500" aria-hidden="true" />
                  Sample Raw Tensor Weights
                </span>
                <ArrowRight className="w-4 h-4 text-slate-400" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('structure')}
                className="flex items-center justify-between px-3 py-2.5 text-sm font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors cursor-pointer"
              >
                <span className="inline-flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-slate-500" aria-hidden="true" />
                  Open {structureLabel}
                </span>
                <ArrowRight className="w-4 h-4 text-slate-400" aria-hidden="true" />
              </button>
            </div>
          </div>
        </section>

        {/* Architecture & Header Metadata Preview */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Architecture & Header Configuration</h2>
            <button
              type="button"
              onClick={() => onNavigate('metadata')}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer whitespace-nowrap"
            >
              View all {model.metadata.length} keys
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
          {keyMetadataPreview.length === 0 ? (
            <p className="text-sm text-slate-500">No scalar metadata entries found in this file.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                    <th className="py-2 pr-4">Key</th>
                    <th className="py-2 px-3">Type</th>
                    <th className="py-2 pl-3">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {keyMetadataPreview.map((entry) => (
                    <tr key={entry.key} className="hover:bg-slate-50/80">
                      <td className="py-2.5 pr-4 font-mono text-xs text-slate-800 break-all">{entry.key}</td>
                      <td className="py-2.5 px-3 font-mono text-xs text-slate-500 whitespace-nowrap">
                        {entry.valueType}
                      </td>
                      <td className="py-2.5 pl-3 font-mono text-xs text-slate-900 break-all">
                        {String(entry.value)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
