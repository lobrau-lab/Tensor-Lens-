import { useEffect, useMemo, useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';
import pythonCliSource from '../../model_inspector.py?raw';
import type { ParsedModel } from '../lib/types';

interface PythonCliPanelProps {
  model: ParsedModel | null;
}

type CliMode = 'inspect' | 'dump-text' | 'sample-weights' | 'edit-meta';

const PIP_INSTALL_CMD = 'pip install numpy onnx gguf';

export function PythonCliPanel({ model }: PythonCliPanelProps) {
  const [mode, setMode] = useState<CliMode>('inspect');
  const [filePath, setFilePath] = useState(model?.fileName ?? 'model.safetensors');
  const [layerName, setLayerName] = useState(model?.tensors[0]?.name ?? 'model.embed_tokens.weight');
  const [editKey, setEditKey] = useState(model?.format === 'gguf' ? 'general.description' : 'license');
  const [editValue, setEditValue] = useState('Audited locally via model_inspector.py');
  const [outPath, setOutPath] = useState(
    model?.format === 'gguf'
      ? 'model_edited.gguf'
      : model?.format === 'safetensors'
        ? 'model_edited.safetensors'
        : 'metadata_dump.json'
  );
  const [copiedTarget, setCopiedTarget] = useState<string | null>(null);

  useEffect(() => {
    if (!model) return;
    setFilePath(model.fileName);
    if (model.tensors[0]?.name) {
      setLayerName(model.tensors[0].name);
    }
    setEditKey(model.format === 'gguf' ? 'general.description' : 'license');
    setOutPath(
      mode === 'dump-text'
        ? 'metadata_dump.json'
        : model.format === 'gguf'
          ? 'model_edited.gguf'
          : 'model_edited.safetensors'
    );
  }, [model, mode]);

  const generatedCommand = useMemo(() => {
    const safeFile = filePath.trim() || 'model.safetensors';
    if (mode === 'inspect') {
      return `python3 model_inspector.py --inspect "${safeFile}"`;
    }
    if (mode === 'dump-text') {
      const out = outPath.trim() || 'metadata_dump.json';
      return `python3 model_inspector.py --dump-text "${safeFile}" --out "${out}"`;
    }
    if (mode === 'sample-weights') {
      const layer = layerName.trim() || 'model.embed_tokens.weight';
      return `python3 model_inspector.py --sample-weights "${safeFile}" --layer "${layer}"`;
    }
    const k = editKey.trim() || 'description';
    const v = editValue.replace(/"/g, '\\"');
    const out = outPath.trim() || 'model_edited.safetensors';
    return `python3 model_inspector.py --edit-meta "${safeFile}" --key "${k}" --value "${v}" --out "${out}"`;
  }, [mode, filePath, layerName, editKey, editValue, outPath]);

  const copyValue = async (target: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTarget(target);
      setTimeout(() => setCopiedTarget(null), 1800);
    } catch {
      // Clipboard API may be restricted in some sandboxed contexts
    }
  };

  const downloadScript = () => {
    const blob = new Blob([pythonCliSource], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'model_inspector.py';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const lines = useMemo(() => pythonCliSource.split('\n'), []);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Python Local CLI Tool (model_inspector.py)</h1>
          <p className="mt-1 text-sm text-slate-600">
            Self-contained, zero-copy Python 3 utility for multi-gigabyte local inspection, metadata export, raw tensor slicing, and non-destructive metadata cloning.
          </p>
        </div>
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => copyValue('script', pythonCliSource)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
          >
            {copiedTarget === 'script' ? (
              <Check className="w-4 h-4 text-emerald-700" aria-hidden="true" />
            ) : (
              <Copy className="w-4 h-4 text-slate-500" aria-hidden="true" />
            )}
            {copiedTarget === 'script' ? 'Copied Script' : 'Copy Full Script'}
          </button>
          <button
            type="button"
            onClick={downloadScript}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors cursor-pointer whitespace-nowrap"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
            Download model_inspector.py
          </button>
        </div>
      </div>

      {/* Minimal Dependencies + Interactive CLI Command Builder */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">1. Install Minimal Dependencies</h2>
            <p className="text-xs text-slate-600 mt-1">
              <code>.safetensors</code>, <code>.gguf</code>, and safe <code>.bin</code> disassembly use Python standard library modules; install <code>numpy</code>, <code>onnx</code>, and <code>gguf</code> for full format coverage.
            </p>
          </div>
          <div className="flex items-center justify-between gap-2 p-3 rounded-lg bg-slate-950 text-slate-100 font-mono text-xs">
            <code className="truncate">{PIP_INSTALL_CMD}</code>
            <button
              type="button"
              onClick={() => copyValue('pip', PIP_INSTALL_CMD)}
              aria-label="Copy pip install command"
              className="px-2 py-1 text-xs font-sans font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded cursor-pointer shrink-0"
            >
              {copiedTarget === 'pip' ? 'Copied' : 'Copy'}
            </button>
          </div>

          <div className="pt-3 border-t border-slate-100 space-y-2 text-xs text-slate-600">
            <p className="font-semibold text-slate-800">Safety & Architecture Guarantees</p>
            <ul className="space-y-1.5 list-disc pl-4">
              <li>Reads only 8-byte uint64 length + UTF-8 JSON header for <code>.safetensors</code>.</li>
              <li>Sequentially parses <code>GGUF</code> magic, KV metadata, vocab, and tensor offsets without reading payloads.</li>
              <li>Loads <code>.onnx</code> via <code>onnx.load(..., load_external_data=False)</code>.</li>
              <li>Disassembles <code>.bin</code> ZIP <code>data.pkl</code> via <code>pickletools</code> — never executes <code>torch.load()</code>.</li>
              <li>Refuses in-place overwrites on <code>--edit-meta</code> and streams tensor payloads in 8 MiB chunks.</li>
            </ul>
          </div>
        </section>

        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-slate-900 inline-flex items-center gap-2 whitespace-nowrap">
              <Terminal className="w-4 h-4 text-slate-500 shrink-0" aria-hidden="true" />
              2. Interactive CLI Command Builder
            </h2>
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg border border-slate-200 overflow-x-auto">
              {(
                [
                  ['inspect', '--inspect'],
                  ['dump-text', '--dump-text'],
                  ['sample-weights', '--sample-weights'],
                  ['edit-meta', '--edit-meta'],
                ] as [CliMode, string][]
              ).map(([m, label]) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => {
                    setMode(m);
                    if (m === 'dump-text') setOutPath('metadata_dump.json');
                    if (m === 'edit-meta') {
                      setOutPath(
                        filePath.endsWith('.gguf') ? 'model_edited.gguf' : 'model_edited.safetensors'
                      );
                    }
                  }}
                  className={`flex-1 px-2.5 py-1.5 text-xs font-mono rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    mode === m ? 'bg-white text-slate-900 shadow-xs font-medium' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="cli-filepath" className="block text-xs font-medium text-slate-700 mb-1">
                Model File Path
              </label>
              <input
                id="cli-filepath"
                type="text"
                value={filePath}
                onChange={(e) => setFilePath(e.target.value)}
                className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>

            {mode === 'sample-weights' && (
              <div>
                <label htmlFor="cli-layer" className="block text-xs font-medium text-slate-700 mb-1">
                  --layer
                </label>
                <input
                  id="cli-layer"
                  type="text"
                  value={layerName}
                  onChange={(e) => setLayerName(e.target.value)}
                  className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
                />
              </div>
            )}

            {(mode === 'dump-text' || mode === 'edit-meta') && (
              <div>
                <label htmlFor="cli-out" className="block text-xs font-medium text-slate-700 mb-1">
                  --out
                </label>
                <input
                  id="cli-out"
                  type="text"
                  value={outPath}
                  onChange={(e) => setOutPath(e.target.value)}
                  className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
                />
              </div>
            )}

            {mode === 'edit-meta' && (
              <>
                <div>
                  <label htmlFor="cli-key" className="block text-xs font-medium text-slate-700 mb-1">
                    --key
                  </label>
                  <input
                    id="cli-key"
                    type="text"
                    value={editKey}
                    onChange={(e) => setEditKey(e.target.value)}
                    className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
                  />
                </div>
                <div>
                  <label htmlFor="cli-value" className="block text-xs font-medium text-slate-700 mb-1">
                    --value
                  </label>
                  <input
                    id="cli-value"
                    type="text"
                    value={editValue}
                    onChange={(e) => setEditValue(e.target.value)}
                    className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
                  />
                </div>
              </>
            )}
          </div>

          <div className="flex items-start justify-between gap-3 p-3.5 rounded-lg bg-slate-950 text-slate-100 font-mono text-xs leading-relaxed">
            <code className="break-all">{generatedCommand}</code>
            <button
              type="button"
              onClick={() => copyValue('cmd', generatedCommand)}
              aria-label="Copy generated CLI command"
              className="px-2.5 py-1 text-xs font-sans font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded cursor-pointer shrink-0"
            >
              {copiedTarget === 'cmd' ? 'Copied' : 'Copy'}
            </button>
          </div>
        </section>
      </div>

      {/* Complete Runnable Source Code Viewer */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-xs text-slate-600">
          <span className="font-mono font-semibold text-slate-900">model_inspector.py</span>
          <span className="font-mono tabular-nums">{lines.length} lines · Complete runnable script</span>
        </div>
        <div className="max-h-[540px] overflow-auto bg-slate-950 text-slate-100 p-4 font-mono text-xs leading-relaxed">
          {lines.map((line, i) => (
            <div key={i} className="flex gap-4">
              <span className="select-none text-slate-600 tabular-nums w-10 text-right shrink-0">
                {i + 1}
              </span>
              <span className="whitespace-pre text-slate-100">{line}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
