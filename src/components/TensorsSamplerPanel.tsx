import { useEffect, useMemo, useState } from 'react';
import { Eye, Search } from 'lucide-react';
import { formatByteSize, formatHexOffset, formatParamCount } from '../lib/numeric';
import { sampleTensorWeights } from '../lib/parsers';
import type { ParsedModel, TensorRecord, WeightSample } from '../lib/types';

interface TensorsSamplerPanelProps {
  model: ParsedModel;
  sourceBlob: Blob;
}

export function TensorsSamplerPanel({ model, sourceBlob }: TensorsSamplerPanelProps) {
  const [search, setSearch] = useState('');
  const [dtypeFilter, setDtypeFilter] = useState<string>('ALL');
  const [sampleCount, setSampleCount] = useState<number>(20);
  const [selectedLayer, setSelectedLayer] = useState<string>(model.tensors[0]?.name ?? '');
  const [sample, setSample] = useState<WeightSample | null>(null);
  const [sampleError, setSampleError] = useState<string | null>(null);
  const [loadingSample, setLoadingSample] = useState(false);

  const dtypes = useMemo(() => ['ALL', ...Object.keys(model.dtypeBreakdown).sort()], [model.dtypeBreakdown]);

  useEffect(() => {
    const first = model.tensors[0]?.name ?? '';
    setSelectedLayer(first);
    setDtypeFilter('ALL');
    setSearch('');
  }, [model]);

  useEffect(() => {
    if (!selectedLayer) {
      setSample(null);
      return;
    }
    let cancelled = false;
    setLoadingSample(true);
    setSampleError(null);
    sampleTensorWeights(sourceBlob, model, selectedLayer, sampleCount)
      .then((res) => {
        if (!cancelled) setSample(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setSample(null);
          setSampleError((err as Error).message);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingSample(false);
      });

    return () => {
      cancelled = true;
    };
  }, [sourceBlob, model, selectedLayer, sampleCount]);

  const filteredTensors = useMemo(() => {
    const q = search.trim().toLowerCase();
    return model.tensors.filter((t) => {
      if (dtypeFilter !== 'ALL' && t.dtype !== dtypeFilter) return false;
      if (q && !t.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [model.tensors, search, dtypeFilter]);

  const maxAbsVal = useMemo(() => {
    if (!sample || sample.values.length === 0) return 1;
    const m = Math.max(...sample.values.map((v) => Math.abs(v)));
    return m > 0 ? m : 1;
  }, [sample]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Tensors & Raw Weight Slice Sampler</h1>
          <p className="mt-1 text-sm text-slate-600">
            Select any tensor row to read its raw numerical weights and hexadecimal bytes directly from disk via zero-copy offset slicing.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative w-60">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
            <label htmlFor="tensor-search" className="sr-only">
              Search tensor names
            </label>
            <input
              id="tensor-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search layer names..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg border border-slate-200">
            {dtypes.slice(0, 6).map((dt) => (
              <button
                key={dt}
                type="button"
                onClick={() => setDtypeFilter(dt)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  dtypeFilter === dt
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {dt}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main Split: Tensor Inventory Table + Raw Weight Slice Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Tensor List */}
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-xs text-slate-600">
            <span>
              Showing <strong className="font-mono tabular-nums text-slate-900">{filteredTensors.length}</strong> of{' '}
              <strong className="font-mono tabular-nums text-slate-900">{model.tensors.length}</strong> tensors
            </span>
            <span className="font-mono tabular-nums">{formatParamCount(model.totalParams)} total params</span>
          </div>
          <div className="overflow-x-auto max-h-[600px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Tensor / Layer Name</th>
                  <th className="py-2.5 px-3">Dtype</th>
                  <th className="py-2.5 px-3 text-right">Shape</th>
                  <th className="py-2.5 px-3 text-right">Offset</th>
                  <th className="py-2.5 px-4 text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredTensors.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-10 text-center text-sm text-slate-500">
                      No tensors match your search criteria.
                    </td>
                  </tr>
                ) : (
                  filteredTensors.map((t: TensorRecord) => {
                    const active = t.name === selectedLayer;
                    return (
                      <tr
                        key={t.name}
                        className={active ? 'bg-blue-50/70' : 'hover:bg-slate-50/90'}
                      >
                        <td className="py-2.5 px-4 font-mono text-xs text-slate-900 break-all">
                          {t.name}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-xs font-medium text-slate-700 whitespace-nowrap">
                          {t.dtype}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-slate-700 whitespace-nowrap">
                          [{t.shape.join(' × ')}]
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-slate-500 whitespace-nowrap">
                          {formatHexOffset(t.byteOffset)}
                        </td>
                        <td className="py-2.5 px-4 text-right whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() => setSelectedLayer(t.name)}
                            aria-label={`Sample weights for ${t.name}`}
                            className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                              active
                                ? 'bg-blue-700 text-white'
                                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                            }`}
                          >
                            <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                            {active ? 'Active' : 'Sample'}
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Weight Slice Sampler Drawer/Card */}
        <section
          aria-label="Raw tensor weight sampler"
          className="xl:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4"
        >
          <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-3">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-slate-900">Raw Numerical Weight Slice</h2>
              <p className="mt-0.5 font-mono text-xs text-slate-600 break-all">
                {selectedLayer || 'Select a tensor from the list'}
              </p>
            </div>
            <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md border border-slate-200 shrink-0">
              {[20, 40].map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setSampleCount(n)}
                  className={`px-2 py-1 text-xs font-mono tabular-nums rounded cursor-pointer ${
                    sampleCount === n ? 'bg-white text-slate-900 shadow-xs font-medium' : 'text-slate-600'
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
          </div>

          {loadingSample && (
            <div className="py-12 text-center text-sm text-slate-500">Reading raw tensor bytes from slice...</div>
          )}

          {sampleError && (
            <div role="alert" className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800">
              {sampleError}
            </div>
          )}

          {!loadingSample && sample && (
            <div className="space-y-4">
              {/* Byte metadata & stats */}
              <div className="grid grid-cols-2 gap-3 text-xs border-b border-slate-100 pb-3">
                <div>
                  <span className="text-slate-500 block">Dtype / Shape</span>
                  <span className="font-mono font-medium text-slate-900">
                    {sample.dtype} · [{sample.shape.join(' × ')}]
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Slice Offset & Bytes</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {formatHexOffset(sample.byteOffset)} ({formatByteSize(sample.bytesRead)})
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Sample Range</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {sample.stats.min.toFixed(5)} .. {sample.stats.max.toFixed(5)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Mean / Std Dev</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {sample.stats.mean.toFixed(5)} ± {sample.stats.std.toFixed(5)}
                  </span>
                </div>
              </div>

              {/* Raw Hex Preview */}
              <div>
                <p className="text-xs font-medium text-slate-500 mb-1">Raw Hex Bytes (First 32 Bytes)</p>
                <div className="p-2.5 rounded-lg bg-slate-900 text-slate-100 font-mono text-[11px] leading-relaxed break-all">
                  {sample.rawHex}
                </div>
              </div>

              {/* Decoded Numerical Values */}
              <div>
                <p className="text-xs font-medium text-slate-500 mb-2">
                  First {sample.values.length} Decoded Numerical Values
                </p>
                <div className="max-h-80 overflow-y-auto border border-slate-200 rounded-lg divide-y divide-slate-100">
                  {sample.values.map((val, idx) => {
                    const ratio = Math.min(100, (Math.abs(val) / maxAbsVal) * 100);
                    return (
                      <div key={idx} className="px-3 py-1.5 flex items-center gap-3 text-xs font-mono tabular-nums">
                        <span className="text-slate-400 w-7 shrink-0">[{String(idx).padStart(2, '0')}]</span>
                        <span className={`w-28 shrink-0 ${val < 0 ? 'text-slate-700' : 'text-blue-800'}`}>
                          {val >= 0 ? `+${val.toFixed(6)}` : val.toFixed(6)}
                        </span>
                        <div className="flex-1 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full ${val >= 0 ? 'bg-blue-600' : 'bg-slate-500'}`}
                            style={{ width: `${Math.max(2, ratio)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
