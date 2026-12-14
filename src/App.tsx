import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  FileCode2,
  FolderOpen,
  Layers,
  LayoutGrid,
  Menu,
  ShieldCheck,
  Sliders,
  Terminal,
  Upload,
  X,
} from 'lucide-react';
import { MetadataEditorPanel } from './components/MetadataEditorPanel';
import { OverviewPanel, type WorkspaceTab } from './components/OverviewPanel';
import { PythonCliPanel } from './components/PythonCliPanel';
import { StructurePanel } from './components/StructurePanel';
import { TensorsSamplerPanel } from './components/TensorsSamplerPanel';
import { formatByteSize, formatHexOffset } from './lib/numeric';
import { buildTextDump, parseModelFile } from './lib/parsers';
import { SAMPLE_FIXTURES } from './lib/sampleModels';
import type { CloneOutput, ParsedModel } from './lib/types';

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('overview');
  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [model, setModel] = useState<ParsedModel | null>(null);
  const [activeFixtureId, setActiveFixtureId] = useState<string | null>(null);
  const [isParsing, setIsParsing] = useState(false);
  const [parseError, setParseError] = useState<string | null>(null);
  const [cloneNotice, setCloneNotice] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadBlob = useCallback(async (blob: Blob, fileName: string, fixtureId: string | null = null, keepNotice = false) => {
    setIsParsing(true);
    setParseError(null);
    if (!keepNotice) setCloneNotice(null);
    try {
      const parsed = await parseModelFile(blob, fileName);
      setSourceBlob(blob);
      setModel(parsed);
      setActiveFixtureId(fixtureId);
    } catch (err) {
      setParseError((err as Error).message);
    } finally {
      setIsParsing(false);
    }
  }, []);

  // Load initial authentic GGUF v3 binary fixture so the workspace is immediately interactive
  useEffect(() => {
    const initial = SAMPLE_FIXTURES[0];
    loadBlob(initial.build(), initial.fileName, initial.id);
  }, [loadBlob]);

  const handleFileSelected = (file: File | undefined) => {
    if (!file) return;
    loadBlob(file, file.name, null);
    setMobileMenuOpen(false);
  };

  const handleInspectClone = async (clone: CloneOutput) => {
    setCloneNotice(
      `Verified binary clone "${clone.suggestedFileName}" re-parsed cleanly (${formatByteSize(clone.plan.newFileSize)}, data offset ${formatHexOffset(clone.plan.newDataStart)}, ${formatByteSize(clone.plan.payloadBytes)} tensor payload untouched).`
    );
    await loadBlob(clone.blob, clone.suggestedFileName, null, true);
  };

  const handleExportDump = (asJson: boolean) => {
    if (!model) return;
    const content = buildTextDump(model, asJson);
    const blob = new Blob([content], { type: asJson ? 'application/json' : 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const base = model.fileName.replace(/\.[^.]+$/, '');
    a.download = `${base}_full_dump.${asJson ? 'json' : 'txt'}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const structureNavLabel =
    model?.format === 'gguf'
      ? 'Vocabulary'
      : model?.format === 'onnx'
        ? 'ONNX Graph'
        : model?.format === 'pytorch-bin'
          ? 'Pickle Audit'
          : 'Raw JSON';

  const navItems: { id: WorkspaceTab; label: string; icon: typeof LayoutGrid }[] = [
    { id: 'overview', label: 'Overview', icon: LayoutGrid },
    { id: 'metadata', label: 'Metadata & Editor', icon: Sliders },
    { id: 'tensors', label: 'Tensors & Weights', icon: Layers },
    { id: 'structure', label: structureNavLabel, icon: BookOpen },
    { id: 'cli', label: 'Python CLI Tool', icon: Terminal },
  ];

  const activeNavLabel = navItems.find((n) => n.id === activeTab)?.label ?? 'Overview';

  const sidebarContent = (
    <div className="flex flex-col h-full bg-slate-100/90 border-r border-slate-200">
      {/* Brand Wordmark */}
      <div className="h-14 px-5 flex items-center justify-between border-b border-slate-200 shrink-0">
        <span className="text-base font-bold tracking-tight text-slate-900 font-display whitespace-nowrap">
          TensorLens
        </span>
        <button
          type="button"
          aria-label="Close navigation menu"
          onClick={() => setMobileMenuOpen(false)}
          className="lg:hidden p-1.5 text-slate-600 hover:text-slate-900 rounded-md cursor-pointer"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Drop / Select Local Model File */}
      <div className="p-4 border-b border-slate-200">
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="w-full p-3.5 text-left rounded-xl bg-white border border-dashed border-slate-300 hover:border-blue-500 hover:bg-blue-50/30 transition-colors cursor-pointer group"
        >
          <div className="flex items-center gap-2.5 text-sm font-medium text-slate-900">
            <Upload className="w-4 h-4 text-blue-700 shrink-0" aria-hidden="true" />
            <span>Drop or Open Model</span>
          </div>
          <p className="mt-1 text-xs text-slate-500 leading-snug">
            .safetensors, .gguf, .onnx, .bin — header-only slice read
          </p>
        </button>
      </div>

      {/* Primary Workspace Navigation */}
      <nav aria-label="Inspector sections" className="p-3 space-y-1">
        <p className="px-2.5 pb-1 text-xs font-medium text-slate-500">Workspace</p>
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setActiveTab(item.id);
                setMobileMenuOpen(false);
              }}
              aria-current={active ? 'page' : undefined}
              className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm font-medium rounded-lg transition-colors cursor-pointer whitespace-nowrap ${
                active
                  ? 'bg-white text-blue-800 shadow-xs border border-slate-200'
                  : 'text-slate-700 hover:bg-slate-200/70 hover:text-slate-900 border border-transparent'
              }`}
            >
              <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-500'}`} aria-hidden="true" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Authentic Binary Sample Fixtures */}
      <div className="mt-auto p-3 border-t border-slate-200 space-y-1.5 overflow-y-auto">
        <p className="px-2.5 pb-1 text-xs font-medium text-slate-500">Sample Binary Models</p>
        {SAMPLE_FIXTURES.map((fixture) => {
          const isSelected = activeFixtureId === fixture.id;
          return (
            <button
              key={fixture.id}
              type="button"
              onClick={() => {
                loadBlob(fixture.build(), fixture.fileName, fixture.id);
                setMobileMenuOpen(false);
              }}
              className={`w-full text-left px-3 py-2 rounded-lg transition-colors cursor-pointer ${
                isSelected
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-700 hover:bg-slate-200/70'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold truncate">{fixture.label}</span>
                <FileCode2
                  className={`w-3.5 h-3.5 shrink-0 ${isSelected ? 'text-slate-300' : 'text-slate-400'}`}
                  aria-hidden="true"
                />
              </div>
              <p className={`text-[11px] truncate mt-0.5 ${isSelected ? 'text-slate-300' : 'text-slate-500'}`}>
                {fixture.subtitle}
              </p>
            </button>
          );
        })}
      </div>
    </div>
  );

  return (
    <div
      className="min-h-screen flex bg-slate-50 text-slate-900"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file) handleFileSelected(file);
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        aria-label="Choose local LLM model file"
        accept=".safetensors,.gguf,.onnx,.bin,.pt,.pth"
        onChange={(e) => {
          handleFileSelected(e.target.files?.[0]);
          e.target.value = '';
        }}
        className="hidden"
      />

      {/* Drag Overlay */}
      {isDragging && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-xs flex items-center justify-center p-6">
          <div className="bg-white border-2 border-dashed border-blue-600 rounded-2xl p-10 max-w-md w-full text-center space-y-2 shadow-xl">
            <Upload className="w-8 h-8 text-blue-700 mx-auto" aria-hidden="true" />
            <p className="text-base font-semibold text-slate-900">Drop model file to inspect locally</p>
            <p className="text-sm text-slate-600">
              Header-only zero-copy parsing for .safetensors, .gguf, .onnx, and PyTorch .bin archives.
            </p>
          </div>
        </div>
      )}

      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 sticky top-0 h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile Slide-Over Sidebar */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-72 max-w-[85vw] h-full shadow-xl">{sidebarContent}</aside>
        </div>
      )}

      {/* Right Main Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb on Left, Single Primary Action on Right */}
        <header className="h-14 sticky top-0 z-20 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 rounded-lg cursor-pointer"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="font-semibold text-slate-900 lg:hidden whitespace-nowrap">TensorLens</span>
              <span className="text-slate-300 lg:hidden" aria-hidden="true">/</span>
              <span className="text-slate-500 hidden sm:inline whitespace-nowrap">Inspector</span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">/</span>
              <span className="font-mono text-xs sm:text-sm text-slate-700 truncate">
                {model?.fileName ?? 'No file loaded'}
              </span>
              <span className="text-slate-300 hidden md:inline" aria-hidden="true">/</span>
              <span className="text-slate-900 font-medium hidden md:inline whitespace-nowrap">
                {activeNavLabel}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {model && (
              <span className="hidden xl:inline text-xs font-mono tabular-nums text-slate-500 whitespace-nowrap">
                {model.formatLabel} · {formatByteSize(model.fileSize)}
              </span>
            )}
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-sm font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FolderOpen className="w-4 h-4" aria-hidden="true" />
              Open Model File
            </button>
          </div>
        </header>

        {/* Main Content Viewport */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-6xl w-full mx-auto">
          {cloneNotice && (
            <div
              role="status"
              className="mb-6 p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-sm text-emerald-950 flex items-start justify-between gap-4"
            >
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="w-4 h-4 text-emerald-700 mt-0.5 shrink-0" aria-hidden="true" />
                <span>{cloneNotice}</span>
              </div>
              <button
                type="button"
                aria-label="Dismiss verification notice"
                onClick={() => setCloneNotice(null)}
                className="text-emerald-700 hover:text-emerald-950 cursor-pointer shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {parseError && (
            <div
              role="alert"
              className="mb-6 p-4 rounded-xl bg-red-50 border border-red-200 text-sm text-red-900 flex items-start justify-between gap-4"
            >
              <div>
                <p className="font-semibold">Unable to parse model file</p>
                <p className="mt-1 text-red-800">{parseError}</p>
              </div>
              <button
                type="button"
                aria-label="Dismiss parse error"
                onClick={() => setParseError(null)}
                className="text-red-700 hover:text-red-900 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {isParsing ? (
            <div className="py-24 text-center space-y-2">
              <p className="text-sm font-medium text-slate-700">Reading binary header slice...</p>
              <p className="text-xs text-slate-500">Tensor payloads remain untouched on disk.</p>
            </div>
          ) : activeTab === 'cli' ? (
            <PythonCliPanel model={model} />
          ) : !model || !sourceBlob ? (
            <div className="bg-white border border-slate-200 rounded-xl p-12 text-center space-y-4">
              <h1 className="text-xl font-bold text-slate-900">Open an LLM Model File to Inspect</h1>
              <p className="text-sm text-slate-600 max-w-lg mx-auto">
                Drop any local <code>.safetensors</code>, <code>.gguf</code>, <code>.onnx</code>, or legacy PyTorch <code>.bin</code> file to inspect headers, metadata, tokenizer vocabulary, and raw weights safely.
              </p>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 cursor-pointer"
              >
                <FolderOpen className="w-4 h-4" aria-hidden="true" />
                Choose Local File
              </button>
            </div>
          ) : activeTab === 'overview' ? (
            <OverviewPanel model={model} onNavigate={setActiveTab} onExportDump={handleExportDump} />
          ) : activeTab === 'metadata' ? (
            <MetadataEditorPanel
              key={model.fileName + model.fileSize}
              model={model}
              sourceBlob={sourceBlob}
              onInspectClone={handleInspectClone}
              onJumpToVocab={() => setActiveTab('structure')}
            />
          ) : activeTab === 'tensors' ? (
            <TensorsSamplerPanel model={model} sourceBlob={sourceBlob} />
          ) : (
            <StructurePanel model={model} />
          )}
        </main>
      </div>
    </div>
  );
}
