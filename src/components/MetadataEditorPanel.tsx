import { useMemo, useState } from 'react';
import { Check, Download, Pencil, Plus, RotateCcw, Search, ShieldCheck, Trash2, X } from 'lucide-react';
import { formatByteSize, formatHexOffset } from '../lib/numeric';
import { cloneModelWithEdits, planModelClone } from '../lib/parsers';
import type { CloneOutput, MetadataEditOp, ParsedModel } from '../lib/types';

interface MetadataEditorPanelProps {
  model: ParsedModel;
  sourceBlob: Blob;
  onInspectClone: (clone: CloneOutput) => Promise<void>;
  onJumpToVocab: () => void;
}

export function MetadataEditorPanel({
  model,
  sourceBlob,
  onInspectClone,
  onJumpToVocab,
}: MetadataEditorPanelProps) {
  const [search, setSearch] = useState('');
  const [stagedEdits, setStagedEdits] = useState<Record<string, MetadataEditOp>>({});
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editDraftValue, setEditDraftValue] = useState('');
  const [newKey, setNewKey] = useState('');
  const [newValue, setNewValue] = useState('');
  const [formError, setFormError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [isCloning, setIsCloning] = useState(false);

  const editList = useMemo(() => Object.values(stagedEdits), [stagedEdits]);

  const clonePlan = useMemo(() => {
    if (!model.editableMetadata || editList.length === 0) return null;
    try {
      return { plan: planModelClone(model, editList), error: null as string | null };
    } catch (err) {
      return { plan: null, error: (err as Error).message };
    }
  }, [model, editList]);

  const mergedRows = useMemo(() => {
    const base = model.metadata.map((entry) => {
      const staged = stagedEdits[entry.key];
      return {
        ...entry,
        staged,
        isNew: false,
      };
    });

    for (const op of editList) {
      if (!op.deleted && !model.metadata.some((m) => m.key === op.key)) {
        base.push({
          key: op.key,
          value: op.value,
          valueType: 'STRING',
          editable: true,
          staged: op,
          isNew: true,
        });
      }
    }

    const q = search.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (row) =>
        row.key.toLowerCase().includes(q) ||
        (!Array.isArray(row.value) && String(row.value).toLowerCase().includes(q)) ||
        (row.staged && row.staged.value.toLowerCase().includes(q))
    );
  }, [model.metadata, stagedEdits, editList, search]);

  const startEdit = (key: string, currentVal: unknown) => {
    setFormError(null);
    setEditingKey(key);
    setEditDraftValue(String(stagedEdits[key]?.value ?? currentVal ?? ''));
  };

  const commitInlineEdit = (key: string, originalVal: unknown) => {
    setFormError(null);
    if (String(originalVal ?? '') === editDraftValue && model.metadata.some((m) => m.key === key)) {
      const next = { ...stagedEdits };
      delete next[key];
      setStagedEdits(next);
    } else {
      setStagedEdits((prev) => ({
        ...prev,
        [key]: { key, value: editDraftValue, deleted: false },
      }));
    }
    setEditingKey(null);
  };

  const toggleDelete = (key: string) => {
    setFormError(null);
    setStagedEdits((prev) => {
      const existing = prev[key];
      if (existing?.deleted) {
        const next = { ...prev };
        delete next[key];
        return next;
      }
      if (!model.metadata.some((m) => m.key === key)) {
        const next = { ...prev };
        delete next[key];
        return next;
      }
      return {
        ...prev,
        [key]: { key, value: '', deleted: true },
      };
    });
  };

  const handleAddKey = (e: React.FormEvent) => {
    e.preventDefault();
    const k = newKey.trim();
    if (!k) {
      setFormError('Metadata key name cannot be empty.');
      return;
    }
    setFormError(null);
    setStagedEdits((prev) => ({
      ...prev,
      [k]: { key: k, value: newValue, deleted: false },
    }));
    setNewKey('');
    setNewValue('');
  };

  const handleDownloadClone = () => {
    if (!model.editableMetadata || editList.length === 0) return;
    setFormError(null);
    setActionMessage(null);
    try {
      const result = cloneModelWithEdits(sourceBlob, model, editList);
      const url = URL.createObjectURL(result.blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = result.suggestedFileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setActionMessage(
        `Downloaded non-destructive clone "${result.suggestedFileName}" (${formatByteSize(result.plan.newFileSize)}). Original file untouched.`
      );
    } catch (err) {
      setFormError((err as Error).message);
    }
  };

  const handleVerifyAndLoadClone = async () => {
    if (!model.editableMetadata || editList.length === 0) return;
    setFormError(null);
    setIsCloning(true);
    try {
      const result = cloneModelWithEdits(sourceBlob, model, editList);
      await onInspectClone(result);
      setStagedEdits({});
      setActionMessage(
        `Verified binary clone "${result.suggestedFileName}" re-parsed cleanly with recalculated data offset ${formatHexOffset(result.plan.newDataStart)}.`
      );
    } catch (err) {
      setFormError((err as Error).message);
    } finally {
      setIsCloning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Metadata Inspector & Non-Destructive Editor</h1>
          <p className="mt-1 text-sm text-slate-600">
            {model.editableMetadata
              ? 'Every header key-value pair is visible in full. Stage edits below to generate a new binary clone with recalculated byte offsets and untouched tensor payloads.'
              : 'All embedded metadata properties decoded safely in read-only mode. Non-destructive binary header cloning is supported for .safetensors and .gguf files.'}
          </p>
        </div>
        <div className="relative w-full sm:w-72">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
          <label htmlFor="metadata-search" className="sr-only">
            Filter metadata keys or values
          </label>
          <input
            id="metadata-search"
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter keys or values..."
            className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
          />
        </div>
      </div>

      {actionMessage && (
        <div
          role="status"
          className="flex items-start justify-between gap-4 p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-sm text-emerald-900"
        >
          <div className="flex items-start gap-2.5">
            <ShieldCheck className="w-4 h-4 text-emerald-700 mt-0.5 shrink-0" aria-hidden="true" />
            <span>{actionMessage}</span>
          </div>
          <button
            type="button"
            aria-label="Dismiss status message"
            onClick={() => setActionMessage(null)}
            className="text-emerald-700 hover:text-emerald-900 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {(formError || clonePlan?.error) && (
        <div role="alert" className="p-4 rounded-xl bg-red-50 border border-red-200 text-sm text-red-900">
          <strong>Validation Error:</strong> {formError ?? clonePlan?.error}
        </div>
      )}

      {/* Staged Non-Destructive Clone Bar */}
      {model.editableMetadata && editList.length > 0 && clonePlan?.plan && (
        <section
          aria-label="Non-destructive clone offset preview"
          className="bg-white border border-blue-200 rounded-xl p-5 space-y-4"
        >
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Staged Non-Destructive Clone ({editList.length} {editList.length === 1 ? 'change' : 'changes'})
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Original file is never modified in place. Tensor weights ({formatByteSize(clonePlan.plan.payloadBytes)}) are sliced zero-copy.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => {
                  setStagedEdits({});
                  setEditingKey(null);
                  setFormError(null);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                Discard Drafts
              </button>
              <button
                type="button"
                onClick={handleVerifyAndLoadClone}
                disabled={isCloning}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-blue-800 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 transition-colors cursor-pointer whitespace-nowrap disabled:opacity-50"
              >
                <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                {isCloning ? 'Verifying...' : 'Verify & Inspect Clone'}
              </button>
              <button
                type="button"
                onClick={handleDownloadClone}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                Download Cloned Binary
              </button>
            </div>
          </div>

          <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3 border-t border-slate-100 text-xs">
            <div>
              <dt className="text-slate-500">Header Bytes</dt>
              <dd className="mt-0.5 font-mono tabular-nums text-slate-900">
                {clonePlan.plan.oldHeaderLength.toLocaleString()} → {clonePlan.plan.newHeaderLength.toLocaleString()} B
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Recalculated Data Start</dt>
              <dd className="mt-0.5 font-mono tabular-nums text-slate-900">
                {formatHexOffset(clonePlan.plan.oldDataStart)} → {formatHexOffset(clonePlan.plan.newDataStart)}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Alignment Padding</dt>
              <dd className="mt-0.5 font-mono tabular-nums text-slate-900">
                {clonePlan.plan.alignment}-byte aligned
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Net File Size Delta</dt>
              <dd className="mt-0.5 font-mono tabular-nums text-slate-900">
                {clonePlan.plan.deltaBytes >= 0 ? `+${clonePlan.plan.deltaBytes}` : clonePlan.plan.deltaBytes} bytes
              </dd>
            </div>
          </dl>
        </section>
      )}

      {/* Add New Metadata Key Form */}
      {model.editableMetadata && (
        <form
          onSubmit={handleAddKey}
          className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col sm:flex-row items-stretch sm:items-end gap-3"
        >
          <div className="flex-1 min-w-0">
            <label htmlFor="new-meta-key" className="block text-xs font-medium text-slate-700 mb-1">
              Add Metadata Key
            </label>
            <input
              id="new-meta-key"
              type="text"
              value={newKey}
              onChange={(e) => setNewKey(e.target.value)}
              placeholder={model.format === 'gguf' ? 'e.g. general.description' : 'e.g. audit_note'}
              className="w-full px-3 py-2 text-sm font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
          <div className="flex-1 min-w-0">
            <label htmlFor="new-meta-value" className="block text-xs font-medium text-slate-700 mb-1">
              Value
            </label>
            <input
              id="new-meta-value"
              type="text"
              value={newValue}
              onChange={(e) => setNewValue(e.target.value)}
              placeholder="Enter exact UTF-8 value..."
              className="w-full px-3 py-2 text-sm font-mono bg-slate-50 border border-slate-300 rounded-lg text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Plus className="w-4 h-4" aria-hidden="true" />
            Stage Key
          </button>
        </form>
      )}

      {/* Full Metadata Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <th className="py-3 px-4 w-1/3">Metadata Key</th>
                <th className="py-3 px-3 w-28">Type</th>
                <th className="py-3 px-4">Value (Unobfuscated)</th>
                {model.editableMetadata && <th className="py-3 px-4 text-right w-32">Actions</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {mergedRows.length === 0 ? (
                <tr>
                  <td colSpan={model.editableMetadata ? 4 : 3} className="py-10 text-center text-sm text-slate-500">
                    No metadata entries match your filter.
                  </td>
                </tr>
              ) : (
                mergedRows.map((row) => {
                  const isEditing = editingKey === row.key;
                  const isDeleted = Boolean(row.staged?.deleted);
                  const isModified = Boolean(row.staged && !row.staged.deleted);
                  const isArray = Array.isArray(row.value);

                  return (
                    <tr
                      key={row.key}
                      className={`${
                        isDeleted
                          ? 'bg-red-50/50 text-slate-400'
                          : isModified
                            ? 'bg-amber-50/50'
                            : 'hover:bg-slate-50/80'
                      }`}
                    >
                      <td className="py-3 px-4 align-top font-mono text-xs font-medium text-slate-900 break-all">
                        <span className={isDeleted ? 'line-through text-slate-400' : ''}>{row.key}</span>
                        {row.isNew && <span className="ml-2 text-emerald-700 font-sans font-medium">New</span>}
                        {!row.isNew && isModified && (
                          <span className="ml-2 text-amber-700 font-sans font-medium">Modified</span>
                        )}
                        {isDeleted && <span className="ml-2 text-red-700 font-sans font-medium">Removed</span>}
                      </td>
                      <td className="py-3 px-3 align-top font-mono text-xs text-slate-500 whitespace-nowrap">
                        {row.valueType}
                      </td>
                      <td className="py-3 px-4 align-top font-mono text-xs text-slate-800 break-all">
                        {isEditing ? (
                          <div className="flex items-center gap-2">
                            <input
                              type="text"
                              aria-label={`Edit value for ${row.key}`}
                              value={editDraftValue}
                              onChange={(e) => setEditDraftValue(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') commitInlineEdit(row.key, row.value);
                                if (e.key === 'Escape') setEditingKey(null);
                              }}
                              autoFocus
                              className="flex-1 min-w-0 px-2.5 py-1.5 text-xs font-mono bg-white border border-blue-500 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                            />
                            <button
                              type="button"
                              aria-label={`Save edit for ${row.key}`}
                              onClick={() => commitInlineEdit(row.key, row.value)}
                              className="p-1.5 text-white bg-blue-700 rounded-md hover:bg-blue-800 cursor-pointer"
                            >
                              <Check className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label={`Cancel edit for ${row.key}`}
                              onClick={() => setEditingKey(null)}
                              className="p-1.5 text-slate-600 bg-slate-100 rounded-md hover:bg-slate-200 cursor-pointer"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        ) : isArray ? (
                          <div className="space-y-1">
                            <div className="text-slate-600">
                              Array of {(row.value as unknown[]).length.toLocaleString('en-US')} elements:{' '}
                              <span className="text-slate-900">
                                {JSON.stringify((row.value as unknown[]).slice(0, 6))}
                              </span>
                            </div>
                            {row.key === 'tokenizer.ggml.tokens' && (
                              <button
                                type="button"
                                onClick={onJumpToVocab}
                                className="text-xs font-sans font-medium text-blue-700 hover:underline cursor-pointer"
                              >
                                Browse all {(row.value as unknown[]).length.toLocaleString('en-US')} tokens in Vocabulary view
                              </button>
                            )}
                          </div>
                        ) : isModified ? (
                          <div className="space-y-1">
                            <div className="text-slate-900 font-medium">{row.staged?.value}</div>
                            {!row.isNew && (
                              <div className="text-slate-400 line-through">Original: {String(row.value)}</div>
                            )}
                          </div>
                        ) : (
                          <span className={isDeleted ? 'line-through text-slate-400' : ''}>{String(row.value)}</span>
                        )}
                      </td>
                      {model.editableMetadata && (
                        <td className="py-3 px-4 align-top text-right whitespace-nowrap">
                          {row.editable && !isEditing && (
                            <div className="inline-flex items-center gap-1.5">
                              {!isDeleted && (
                                <button
                                  type="button"
                                  aria-label={`Edit ${row.key}`}
                                  onClick={() => startEdit(row.key, row.value)}
                                  className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer"
                                >
                                  <Pencil className="w-3 h-3" aria-hidden="true" />
                                  Edit
                                </button>
                              )}
                              <button
                                type="button"
                                aria-label={isDeleted ? `Restore ${row.key}` : `Remove ${row.key}`}
                                onClick={() => toggleDelete(row.key)}
                                className="p-1.5 text-slate-500 hover:text-red-700 hover:bg-red-50 rounded-md transition-colors cursor-pointer"
                              >
                                {isDeleted ? <RotateCcw className="w-3.5 h-3.5" /> : <Trash2 className="w-3.5 h-3.5" />}
                              </button>
                            </div>
                          )}
                        </td>
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
