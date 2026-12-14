import { useMemo, useState } from 'react';
import { Check, Copy, Download, Search, ShieldAlert, ShieldCheck } from 'lucide-react';
import { formatByteSize } from '../lib/numeric';
import type { ParsedModel } from '../lib/types';

interface StructurePanelProps {
  model: ParsedModel;
}

const TOKENS_PER_PAGE = 50;

export function StructurePanel({ model }: StructurePanelProps) {
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [copied, setCopied] = useState(false);

  const copyText = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored in sandboxed iframes
    }
  };

  // 1. GGUF Embedded Tokenizer Vocabulary Explorer
  if (model.format === 'gguf') {
    const tokens = model.tokenizerTokens ?? [];
    const scores = model.tokenizerScores ?? [];
    const filtered = useMemo(() => {
      const q = search.trim().toLowerCase();
      const rows = tokens.map((tok, id) => ({
        id,
        token: tok,
        score: scores[id],
      }));
      if (!q) return rows;
      return rows.filter(
        (r) => r.token.toLowerCase().includes(q) || String(r.id) === q
      );
    }, [tokens, scores, search]);

    const totalPages = Math.max(1, Math.ceil(filtered.length / TOKENS_PER_PAGE));
    const safePage = Math.min(page, totalPages - 1);
    const slice = filtered.slice(safePage * TOKENS_PER_PAGE, (safePage + 1) * TOKENS_PER_PAGE);

    const downloadVocab = () => {
      const content = JSON.stringify(
        tokens.map((token, id) => ({ id, token, score: scores[id] ?? null })),
        null,
        2
      );
      const blob = new Blob([content], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${model.fileName.replace(/\.gguf$/i, '')}_vocabulary.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    };

    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <h1 className="text-xl font-bold text-slate-900">Embedded Tokenizer Vocabulary</h1>
            <p className="mt-1 text-sm text-slate-600">
              All {tokens.length.toLocaleString('en-US')} tokens decoded directly from <code className="text-xs">tokenizer.ggml.tokens</code> with literal whitespace and special token symbols preserved.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <div className="relative w-60">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
              <label htmlFor="vocab-search" className="sr-only">
                Search tokens or token ID
              </label>
              <input
                id="vocab-search"
                type="search"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(0);
                }}
                placeholder="Search token text or ID..."
                className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>
            <button
              type="button"
              onClick={downloadVocab}
              disabled={tokens.length === 0}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
            >
              <Download className="w-4 h-4" aria-hidden="true" />
              Export Vocab JSON
            </button>
          </div>
        </div>

        {tokens.length === 0 ? (
          <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
            This GGUF file does not embed a <code>tokenizer.ggml.tokens</code> vocabulary array.
          </div>
        ) : (
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                    <th className="py-2.5 px-4 w-24">Token ID</th>
                    <th className="py-2.5 px-4">Escaped Literal</th>
                    <th className="py-2.5 px-4">Rendered Token</th>
                    <th className="py-2.5 px-4 text-right w-36">Log Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {slice.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-50/80">
                      <td className="py-2 px-4 font-mono tabular-nums text-xs text-slate-500">{row.id}</td>
                      <td className="py-2 px-4 font-mono text-xs text-slate-900">{JSON.stringify(row.token)}</td>
                      <td className="py-2 px-4 font-mono text-xs text-blue-900">{row.token}</td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-xs text-slate-600">
                        {row.score !== undefined ? row.score.toFixed(4) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600">
              <span className="font-mono tabular-nums">
                Page {safePage + 1} of {totalPages} ({filtered.length.toLocaleString()} matching tokens)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={safePage === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="px-3 py-1.5 font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={safePage >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  className="px-3 py-1.5 font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  // 2. ONNX Computation Graph View
  if (model.format === 'onnx' && model.onnxGraph) {
    const graph = model.onnxGraph;
    const filteredNodes = useMemo(() => {
      const q = search.trim().toLowerCase();
      if (!q) return graph.nodes;
      return graph.nodes.filter(
        (n) =>
          n.name.toLowerCase().includes(q) ||
          n.opType.toLowerCase().includes(q) ||
          n.inputs.some((i) => i.toLowerCase().includes(q)) ||
          n.outputs.some((o) => o.toLowerCase().includes(q))
      );
    }, [graph.nodes, search]);

    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <h1 className="text-xl font-bold text-slate-900">ONNX Computation Graph</h1>
            <p className="mt-1 text-sm text-slate-600">
              Graph <code className="text-xs font-medium">{graph.graphName}</code> · IR v{graph.irVersion} · Opset{' '}
              {graph.opsets.map((o) => `${o.domain}@v${o.version}`).join(', ')}
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
            <label htmlFor="onnx-node-search" className="sr-only">
              Filter computation nodes
            </label>
            <input
              id="onnx-node-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter op_type or node..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
        </div>

        {/* Inputs & Outputs */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <h2 className="text-sm font-semibold text-slate-900">Graph Inputs ({graph.inputs.length})</h2>
            <div className="divide-y divide-slate-100">
              {graph.inputs.map((inp) => (
                <div key={inp.name} className="py-2 flex items-center justify-between gap-3 font-mono text-xs">
                  <span className="font-medium text-slate-900">{inp.name}</span>
                  <span className="text-slate-600 tabular-nums">
                    {inp.dtype} [{inp.shape.join(' × ')}]
                  </span>
                </div>
              ))}
            </div>
          </section>
          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <h2 className="text-sm font-semibold text-slate-900">Graph Outputs ({graph.outputs.length})</h2>
            <div className="divide-y divide-slate-100">
              {graph.outputs.map((out) => (
                <div key={out.name} className="py-2 flex items-center justify-between gap-3 font-mono text-xs">
                  <span className="font-medium text-slate-900">{out.name}</span>
                  <span className="text-slate-600 tabular-nums">
                    {out.dtype} [{out.shape.join(' × ')}]
                  </span>
                </div>
              ))}
            </div>
          </section>
        </div>

        {/* Nodes Table */}
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-4 w-16">#</th>
                  <th className="py-2.5 px-3 w-40">Op Type</th>
                  <th className="py-2.5 px-3">Node Name</th>
                  <th className="py-2.5 px-3">Inputs</th>
                  <th className="py-2.5 px-4">Outputs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-xs">
                {filteredNodes.map((node, idx) => (
                  <tr key={`${node.name}-${idx}`} className="hover:bg-slate-50/80">
                    <td className="py-2.5 px-4 tabular-nums text-slate-400">{idx}</td>
                    <td className="py-2.5 px-3 font-semibold text-blue-800">{node.opType}</td>
                    <td className="py-2.5 px-3 text-slate-900">{node.name}</td>
                    <td className="py-2.5 px-3 text-slate-600 break-all">{node.inputs.join(', ')}</td>
                    <td className="py-2.5 px-4 text-slate-800 break-all">{node.outputs.join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    );
  }

  // 3. PyTorch .bin Safe Pickle Bytecode Disassembler
  if (model.format === 'pytorch-bin' && model.pickleAudit) {
    const audit = model.pickleAudit;
    const filteredOps = useMemo(() => {
      const q = search.trim().toLowerCase();
      if (!q) return audit.disassembly;
      return audit.disassembly.filter(
        (d) => d.opcode.toLowerCase().includes(q) || d.arg.toLowerCase().includes(q)
      );
    }, [audit.disassembly, search]);

    const isClean = audit.suspiciousGlobals.length === 0;

    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <h1 className="text-xl font-bold text-slate-900">Safe Pickle Bytecode Disassembler</h1>
            <p className="mt-1 text-sm text-slate-600">
              Static disassembly of <code className="text-xs">{audit.pickleEntry}</code> ({audit.opcodeCount} opcodes). Zero bytecode was executed.
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
            <label htmlFor="pickle-op-search" className="sr-only">
              Filter pickle opcodes
            </label>
            <input
              id="pickle-op-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter opcode or symbol..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
        </div>

        {/* Security Audit Summary */}
        <div
          className={`p-4 rounded-xl border text-sm flex items-start gap-3 ${
            isClean
              ? 'bg-emerald-50 border-emerald-200 text-emerald-950'
              : 'bg-red-50 border-red-200 text-red-950'
          }`}
        >
          {isClean ? (
            <ShieldCheck className="w-5 h-5 text-emerald-700 shrink-0 mt-0.5" aria-hidden="true" />
          ) : (
            <ShieldAlert className="w-5 h-5 text-red-700 shrink-0 mt-0.5" aria-hidden="true" />
          )}
          <div>
            <p className="font-semibold">
              {isClean
                ? 'Security Audit: Clean (Standard PyTorch Tensor Globals Only)'
                : `Security Warning: ${audit.suspiciousGlobals.length} Non-Standard Pickle Global(s) Detected`}
            </p>
            <p className="text-xs mt-1 opacity-90">
              Imported globals:{' '}
              <span className="font-mono">
                {audit.importedGlobals.map((g) => `${g.module}.${g.name}`).join(', ') || 'None'}
              </span>
            </p>
          </div>
        </div>

        {/* ZIP Archive Members + Opcode Stream */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <section className="lg:col-span-4 bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-700">
              ZIP Archive Members ({audit.zipMembers.length})
            </div>
            <div className="divide-y divide-slate-100 max-h-[520px] overflow-y-auto">
              {audit.zipMembers.map((m) => (
                <div key={m.name} className="px-4 py-2.5 flex items-center justify-between gap-2 text-xs font-mono">
                  <span className="text-slate-800 truncate">{m.name}</span>
                  <span className="text-slate-500 tabular-nums shrink-0">{formatByteSize(m.uncompressedSize)}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-xs font-semibold text-slate-700">
              <span>Disassembled Pickle Opcodes ({filteredOps.length})</span>
              <span className="font-mono font-normal text-slate-500">pickletools-compatible trace</span>
            </div>
            <div className="max-h-[520px] overflow-y-auto bg-slate-950 text-slate-100 p-4 font-mono text-xs leading-relaxed">
              {filteredOps.map((line, i) => (
                <div
                  key={`${line.offset}-${i}`}
                  className={`flex gap-4 py-0.5 ${line.suspicious ? 'bg-red-900/50 text-red-200 px-1 rounded' : ''}`}
                >
                  <span className="text-slate-500 tabular-nums w-12 text-right shrink-0">{line.offset}:</span>
                  <span className="text-blue-300 w-36 shrink-0">{line.opcode}</span>
                  <span className="text-slate-200 break-all">{line.arg}</span>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    );
  }

  // 4. Safetensors Raw UTF-8 JSON Header
  const rawJsonString = JSON.stringify(model.rawHeaderJson ?? {}, null, 2);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Raw Safetensors UTF-8 JSON Header</h1>
          <p className="mt-1 text-sm text-slate-600">
            Exact bytes read from offset 0x00000008 to 0x{model.dataStart.toString(16).padStart(8, '0')} ({formatByteSize(model.headerLength)}) with zero omissions.
          </p>
        </div>
        <button
          type="button"
          onClick={() => copyText(rawJsonString)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
        >
          {copied ? <Check className="w-4 h-4 text-emerald-700" /> : <Copy className="w-4 h-4 text-slate-500" />}
          {copied ? 'Copied JSON' : 'Copy Raw JSON'}
        </button>
      </div>

      <pre className="p-5 rounded-xl bg-slate-950 text-slate-100 font-mono text-xs leading-relaxed overflow-x-auto max-h-[620px] overflow-y-auto border border-slate-800">
        {rawJsonString}
      </pre>
    </div>
  );
}
