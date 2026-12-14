import {
  bytesToHex,
  computeSampleStats,
  decodeNumericSlice,
  GGML_QUANT_TYPES,
  SAFETENSORS_DTYPE_BYTES,
} from './numeric';
import type {
  ByteRegion,
  CloneOutput,
  ClonePlan,
  MetadataEditOp,
  MetadataEntry,
  ModelFormat,
  OnnxGraphData,
  OnnxNodeInfo,
  OnnxValueInfo,
  ParsedModel,
  PickleAuditData,
  PickleOpcodeLine,
  TensorRecord,
  WeightSample,
} from './types';

const textDecoder = new TextDecoder('utf-8', { fatal: false });
const textEncoder = new TextEncoder();

// ---------------------------------------------------------------------------
// Format Detection
// ---------------------------------------------------------------------------

export async function detectModelFormat(blob: Blob, fileName: string): Promise<ModelFormat> {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.safetensors')) return 'safetensors';
  if (lower.endsWith('.gguf')) return 'gguf';
  if (lower.endsWith('.onnx')) return 'onnx';
  if (lower.endsWith('.bin') || lower.endsWith('.pt') || lower.endsWith('.pth')) return 'pytorch-bin';

  const head = new Uint8Array(await blob.slice(0, 8).arrayBuffer());
  if (head.length >= 4 && head[0] === 0x47 && head[1] === 0x47 && head[2] === 0x55 && head[3] === 0x46) {
    return 'gguf';
  }
  if (head.length >= 2 && head[0] === 0x50 && head[1] === 0x4b) {
    return 'pytorch-bin';
  }
  throw new Error(
    `Unrecognized model format for "${fileName}". Supported formats: .safetensors, .gguf, .onnx, and PyTorch .bin archives.`
  );
}

function summarizeTensors(tensors: TensorRecord[]): { totalParams: number; dtypeBreakdown: Record<string, number> } {
  let totalParams = 0;
  const dtypeBreakdown: Record<string, number> = {};
  for (const t of tensors) {
    totalParams += t.numParams;
    dtypeBreakdown[t.dtype] = (dtypeBreakdown[t.dtype] ?? 0) + 1;
  }
  return { totalParams, dtypeBreakdown };
}

function prod(dims: number[]): number {
  if (dims.length === 0) return 1;
  return dims.reduce((a, b) => a * b, 1);
}

// ---------------------------------------------------------------------------
// 1. Safetensors Header-Only Parser & Non-Destructive Cloner
// ---------------------------------------------------------------------------

export async function parseSafetensors(blob: Blob, fileName: string): Promise<ParsedModel> {
  if (blob.size < 8) {
    throw new Error('Invalid .safetensors file: file is smaller than the 8-byte header length prefix.');
  }
  const lenBuf = await blob.slice(0, 8).arrayBuffer();
  const lenView = new DataView(lenBuf);
  const headerLenBig = lenView.getBigUint64(0, true);
  if (headerLenBig <= 0n || headerLenBig > BigInt(blob.size - 8) || headerLenBig > 512n * 1024n * 1024n) {
    throw new Error(
      `Corrupted .safetensors header length (${headerLenBig.toString()} bytes) for file size ${blob.size} bytes.`
    );
  }
  const headerLen = Number(headerLenBig);
  const headerBytes = new Uint8Array(await blob.slice(8, 8 + headerLen).arrayBuffer());
  let rawHeader: Record<string, unknown>;
  try {
    rawHeader = JSON.parse(textDecoder.decode(headerBytes));
  } catch (err) {
    throw new Error(`Invalid UTF-8 JSON header in .safetensors file: ${(err as Error).message}`);
  }

  const dataStart = 8 + headerLen;
  const metadata: MetadataEntry[] = [];
  const rawMeta = (rawHeader.__metadata__ ?? {}) as Record<string, unknown>;
  if (rawMeta && typeof rawMeta === 'object') {
    for (const [k, v] of Object.entries(rawMeta)) {
      metadata.push({
        key: k,
        value: v,
        valueType: 'STRING',
        editable: true,
      });
    }
  }

  const tensors: TensorRecord[] = [];
  for (const [key, val] of Object.entries(rawHeader)) {
    if (key === '__metadata__') continue;
    const entry = val as { dtype?: string; shape?: number[]; data_offsets?: [number, number] };
    if (!entry || !Array.isArray(entry.data_offsets) || !Array.isArray(entry.shape)) continue;
    const [relStart, relEnd] = entry.data_offsets;
    tensors.push({
      name: key,
      dtype: String(entry.dtype ?? 'F32'),
      shape: entry.shape.map((d) => Number(d)),
      numParams: prod(entry.shape.map((d) => Number(d))),
      byteOffset: dataStart + relStart,
      byteLength: Math.max(0, relEnd - relStart),
      relativeOffset: relStart,
    });
  }

  const { totalParams, dtypeBreakdown } = summarizeTensors(tensors);
  const byteRegions: ByteRegion[] = [
    { label: 'Header Length (uint64 LE)', start: 0, end: 8, kind: 'magic' },
    { label: 'UTF-8 JSON Header', start: 8, end: dataStart, kind: 'header' },
    { label: 'Tensor Binary Payload', start: dataStart, end: blob.size, kind: 'tensors' },
  ];

  return {
    fileName,
    fileSize: blob.size,
    format: 'safetensors',
    formatLabel: 'Safetensors',
    version: '1.0',
    headerLength: headerLen,
    dataStart,
    alignment: 8,
    totalParams,
    dtypeBreakdown,
    metadata,
    rawHeaderJson: rawHeader,
    tensors,
    byteRegions,
    editableMetadata: true,
  };
}

export function planSafetensorsClone(model: ParsedModel, edits: MetadataEditOp[]): {
  plan: ClonePlan;
  headerBytes: Uint8Array;
} {
  const nextHeader: Record<string, unknown> = { ...(model.rawHeaderJson ?? {}) };
  const nextMeta: Record<string, string> = {};
  for (const m of model.metadata) {
    nextMeta[m.key] = String(m.value ?? '');
  }
  const changedKeys: string[] = [];
  for (const op of edits) {
    if (op.deleted) {
      if (op.key in nextMeta) {
        delete nextMeta[op.key];
        changedKeys.push(op.key);
      }
    } else {
      if (nextMeta[op.key] !== op.value) {
        nextMeta[op.key] = op.value;
        changedKeys.push(op.key);
      }
    }
  }

  if (Object.keys(nextMeta).length > 0) {
    nextHeader.__metadata__ = nextMeta;
  } else {
    delete nextHeader.__metadata__;
  }

  const unpadded = textEncoder.encode(JSON.stringify(nextHeader));
  const padLen = (8 - (unpadded.byteLength % 8)) % 8;
  const padded = new Uint8Array(unpadded.byteLength + padLen);
  padded.set(unpadded, 0);
  for (let i = 0; i < padLen; i++) padded[unpadded.byteLength + i] = 0x20; // ASCII space

  const payloadBytes = Math.max(0, model.fileSize - model.dataStart);
  const newDataStart = 8 + padded.byteLength;
  const newFileSize = newDataStart + payloadBytes;

  return {
    headerBytes: padded,
    plan: {
      oldHeaderLength: model.headerLength,
      newHeaderLength: padded.byteLength,
      oldDataStart: model.dataStart,
      newDataStart,
      payloadBytes,
      newFileSize,
      alignment: 8,
      deltaBytes: newFileSize - model.fileSize,
      changedKeys,
    },
  };
}

export function cloneSafetensors(
  originalBlob: Blob,
  model: ParsedModel,
  edits: MetadataEditOp[]
): CloneOutput {
  const { plan, headerBytes } = planSafetensorsClone(model, edits);
  const lenPrefix = new ArrayBuffer(8);
  new DataView(lenPrefix).setBigUint64(0, BigInt(headerBytes.byteLength), true);

  // Zero-copy slice of the original tensor payload — never loads weights into RAM!
  const payloadSlice = originalBlob.slice(model.dataStart);
  const clonedBlob = new Blob([lenPrefix, headerBytes as BlobPart, payloadSlice], {
    type: 'application/octet-stream',
  });
  const base = model.fileName.replace(/\.safetensors$/i, '');
  return {
    blob: clonedBlob,
    suggestedFileName: `${base}_edited.safetensors`,
    plan,
  };
}

// ---------------------------------------------------------------------------
// 2. GGUF Sequential Binary Header Parser & Non-Destructive Cloner
// ---------------------------------------------------------------------------

export const GGUF_TYPE_IDS = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

const GGUF_TYPE_NAME_BY_ID: Record<number, string> = {
  0: 'UINT8',
  1: 'INT8',
  2: 'UINT16',
  3: 'INT16',
  4: 'UINT32',
  5: 'INT32',
  6: 'FLOAT32',
  7: 'BOOL',
  8: 'STRING',
  9: 'ARRAY',
  10: 'UINT64',
  11: 'INT64',
  12: 'FLOAT64',
};

class BinaryReader {
  private view: DataView;
  private bytes: Uint8Array;
  public offset = 0;

  constructor(buf: ArrayBuffer) {
    this.view = new DataView(buf);
    this.bytes = new Uint8Array(buf);
  }

  public ensure(n: number): void {
    if (this.offset + n > this.bytes.byteLength) {
      throw new RangeError('NEED_MORE_BYTES');
    }
  }

  public readBytes(n: number): Uint8Array {
    this.ensure(n);
    const slice = this.bytes.subarray(this.offset, this.offset + n);
    this.offset += n;
    return slice;
  }

  public readU8(): number {
    this.ensure(1);
    return this.view.getUint8(this.offset++);
  }
  public readI8(): number {
    this.ensure(1);
    return this.view.getInt8(this.offset++);
  }
  public readU16(): number {
    this.ensure(2);
    const v = this.view.getUint16(this.offset, true);
    this.offset += 2;
    return v;
  }
  public readI16(): number {
    this.ensure(2);
    const v = this.view.getInt16(this.offset, true);
    this.offset += 2;
    return v;
  }
  public readU32(): number {
    this.ensure(4);
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }
  public readI32(): number {
    this.ensure(4);
    const v = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return v;
  }
  public readF32(): number {
    this.ensure(4);
    const v = this.view.getFloat32(this.offset, true);
    this.offset += 4;
    return v;
  }
  public readU64(): number {
    this.ensure(8);
    const v = Number(this.view.getBigUint64(this.offset, true));
    this.offset += 8;
    return v;
  }
  public readI64(): number {
    this.ensure(8);
    const v = Number(this.view.getBigInt64(this.offset, true));
    this.offset += 8;
    return v;
  }
  public readF64(): number {
    this.ensure(8);
    const v = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return v;
  }
  public readGgufString(): string {
    const len = this.readU64();
    if (len > 128 * 1024 * 1024) {
      throw new Error(`Invalid GGUF string length: ${len}`);
    }
    return textDecoder.decode(this.readBytes(len));
  }
}

class BinaryWriter {
  private chunks: Uint8Array[] = [];
  public totalLength = 0;

  public writeBytes(b: Uint8Array): void {
    this.chunks.push(b);
    this.totalLength += b.byteLength;
  }
  public writeU8(v: number): void {
    this.writeBytes(new Uint8Array([v & 0xff]));
  }
  public writeI8(v: number): void {
    const b = new ArrayBuffer(1);
    new DataView(b).setInt8(0, v);
    this.writeBytes(new Uint8Array(b));
  }
  public writeU16(v: number): void {
    const b = new ArrayBuffer(2);
    new DataView(b).setUint16(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeI16(v: number): void {
    const b = new ArrayBuffer(2);
    new DataView(b).setInt16(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeU32(v: number): void {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeI32(v: number): void {
    const b = new ArrayBuffer(4);
    new DataView(b).setInt32(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeF32(v: number): void {
    const b = new ArrayBuffer(4);
    new DataView(b).setFloat32(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeU64(v: number): void {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigUint64(0, BigInt(Math.max(0, Math.trunc(v))), true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeI64(v: number): void {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigInt64(0, BigInt(Math.trunc(v)), true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeF64(v: number): void {
    const b = new ArrayBuffer(8);
    new DataView(b).setFloat64(0, v, true);
    this.writeBytes(new Uint8Array(b));
  }
  public writeGgufString(s: string): void {
    const encoded = textEncoder.encode(s);
    this.writeU64(encoded.byteLength);
    this.writeBytes(encoded);
  }
  public toUint8Array(): Uint8Array {
    const out = new Uint8Array(this.totalLength);
    let pos = 0;
    for (const c of this.chunks) {
      out.set(c, pos);
      pos += c.byteLength;
    }
    return out;
  }
}

function readGgufValue(r: BinaryReader, typeId: number): { value: unknown; elemTypeId?: number } {
  switch (typeId) {
    case GGUF_TYPE_IDS.UINT8:
      return { value: r.readU8() };
    case GGUF_TYPE_IDS.INT8:
      return { value: r.readI8() };
    case GGUF_TYPE_IDS.UINT16:
      return { value: r.readU16() };
    case GGUF_TYPE_IDS.INT16:
      return { value: r.readI16() };
    case GGUF_TYPE_IDS.UINT32:
      return { value: r.readU32() };
    case GGUF_TYPE_IDS.INT32:
      return { value: r.readI32() };
    case GGUF_TYPE_IDS.FLOAT32:
      return { value: r.readF32() };
    case GGUF_TYPE_IDS.BOOL:
      return { value: r.readU8() !== 0 };
    case GGUF_TYPE_IDS.STRING:
      return { value: r.readGgufString() };
    case GGUF_TYPE_IDS.UINT64:
      return { value: r.readU64() };
    case GGUF_TYPE_IDS.INT64:
      return { value: r.readI64() };
    case GGUF_TYPE_IDS.FLOAT64:
      return { value: r.readF64() };
    case GGUF_TYPE_IDS.ARRAY: {
      const elemTypeId = r.readU32();
      const count = r.readU64();
      const arr: unknown[] = new Array(count);
      for (let i = 0; i < count; i++) {
        arr[i] = readGgufValue(r, elemTypeId).value;
      }
      return { value: arr, elemTypeId };
    }
    default:
      throw new Error(`Unknown GGUF metadata type ID: ${typeId}`);
  }
}

function writeGgufValue(w: BinaryWriter, typeId: number, value: unknown, elemTypeId?: number): void {
  switch (typeId) {
    case GGUF_TYPE_IDS.UINT8:
      w.writeU8(Number(value));
      return;
    case GGUF_TYPE_IDS.INT8:
      w.writeI8(Number(value));
      return;
    case GGUF_TYPE_IDS.UINT16:
      w.writeU16(Number(value));
      return;
    case GGUF_TYPE_IDS.INT16:
      w.writeI16(Number(value));
      return;
    case GGUF_TYPE_IDS.UINT32:
      w.writeU32(Number(value));
      return;
    case GGUF_TYPE_IDS.INT32:
      w.writeI32(Number(value));
      return;
    case GGUF_TYPE_IDS.FLOAT32:
      w.writeF32(Number(value));
      return;
    case GGUF_TYPE_IDS.BOOL:
      w.writeU8(value ? 1 : 0);
      return;
    case GGUF_TYPE_IDS.STRING:
      w.writeGgufString(String(value));
      return;
    case GGUF_TYPE_IDS.UINT64:
      w.writeU64(Number(value));
      return;
    case GGUF_TYPE_IDS.INT64:
      w.writeI64(Number(value));
      return;
    case GGUF_TYPE_IDS.FLOAT64:
      w.writeF64(Number(value));
      return;
    case GGUF_TYPE_IDS.ARRAY: {
      const arr = Array.isArray(value) ? value : [];
      const et = elemTypeId ?? GGUF_TYPE_IDS.STRING;
      w.writeU32(et);
      w.writeU64(arr.length);
      for (const item of arr) {
        writeGgufValue(w, et, item);
      }
      return;
    }
    default:
      throw new Error(`Cannot serialize GGUF type ID: ${typeId}`);
  }
}

function alignOffset(offset: number, alignment: number): number {
  const rem = offset % alignment;
  return rem === 0 ? offset : offset + (alignment - rem);
}

export async function parseGguf(blob: Blob, fileName: string): Promise<ParsedModel> {
  // Dynamically read only the header window (starting at 4 MiB, expanding only if vocab is huge)
  let windowSize = Math.min(blob.size, 4 * 1024 * 1024);

  while (true) {
    const buf = await blob.slice(0, windowSize).arrayBuffer();
    const r = new BinaryReader(buf);
    try {
      const magic = textDecoder.decode(r.readBytes(4));
      if (magic !== 'GGUF') {
        throw new Error(`Invalid GGUF magic header: "${magic}" (expected "GGUF").`);
      }
      const version = r.readU32();
      if (version < 1 || version > 3) {
        throw new Error(`Unsupported GGUF version: ${version}`);
      }
      const tensorCount = version === 1 ? r.readU32() : r.readU64();
      const kvCount = version === 1 ? r.readU32() : r.readU64();

      const metadata: MetadataEntry[] = [];
      let alignment = 32;
      let tokenizerTokens: string[] | undefined;
      let tokenizerScores: number[] | undefined;

      for (let i = 0; i < kvCount; i++) {
        const key = r.readGgufString();
        const typeId = r.readU32();
        const { value, elemTypeId } = readGgufValue(r, typeId);
        if (key === 'general.alignment' && typeof value === 'number' && value > 0) {
          alignment = value;
        }
        if (key === 'tokenizer.ggml.tokens' && Array.isArray(value)) {
          tokenizerTokens = value.map((v) => String(v));
        }
        if (key === 'tokenizer.ggml.scores' && Array.isArray(value)) {
          tokenizerScores = value.map((v) => Number(v));
        }
        const typeLabel =
          typeId === GGUF_TYPE_IDS.ARRAY && elemTypeId !== undefined
            ? `ARRAY<${GGUF_TYPE_NAME_BY_ID[elemTypeId] ?? elemTypeId}>`
            : GGUF_TYPE_NAME_BY_ID[typeId] ?? `TYPE_${typeId}`;

        metadata.push({
          key,
          value,
          valueType: typeLabel,
          ggufTypeId: typeId,
          ggufArrayElemTypeId: elemTypeId,
          editable: version >= 2 && typeId !== GGUF_TYPE_IDS.ARRAY,
        });
      }

      const rawTensors: { name: string; dims: number[]; ggmlTypeId: number; relOffset: number }[] = [];
      for (let i = 0; i < tensorCount; i++) {
        const name = r.readGgufString();
        const nDims = r.readU32();
        const dims: number[] = [];
        for (let d = 0; d < nDims; d++) {
          dims.push(r.readU64());
        }
        const ggmlTypeId = r.readU32();
        const relOffset = r.readU64();
        rawTensors.push({ name, dims, ggmlTypeId, relOffset });
      }

      const headerLength = r.offset;
      const dataStart = alignOffset(headerLength, alignment);

      const tensors: TensorRecord[] = rawTensors.map((rt) => {
        const qinfo = GGML_QUANT_TYPES[rt.ggmlTypeId] ?? {
          name: `GGML_${rt.ggmlTypeId}`,
          blockSize: 1,
          bytesPerBlock: 4,
        };
        const numParams = prod(rt.dims);
        const blocks = Math.ceil(numParams / qinfo.blockSize);
        return {
          name: rt.name,
          dtype: qinfo.name,
          shape: rt.dims,
          numParams,
          byteOffset: dataStart + rt.relOffset,
          byteLength: blocks * qinfo.bytesPerBlock,
          relativeOffset: rt.relOffset,
          ggmlTypeId: rt.ggmlTypeId,
        };
      });

      const { totalParams, dtypeBreakdown } = summarizeTensors(tensors);
      const byteRegions: ByteRegion[] = [
        { label: 'GGUF Magic & Counts', start: 0, end: version === 1 ? 16 : 24, kind: 'magic' },
        { label: 'KV Metadata & Tensor Descriptors', start: version === 1 ? 16 : 24, end: headerLength, kind: 'header' },
      ];
      if (dataStart > headerLength) {
        byteRegions.push({
          label: `Zero Alignment Padding (${alignment}-byte)`,
          start: headerLength,
          end: dataStart,
          kind: 'padding',
        });
      }
      byteRegions.push({
        label: 'Aligned Tensor Weight Data',
        start: dataStart,
        end: blob.size,
        kind: 'tensors',
      });

      return {
        fileName,
        fileSize: blob.size,
        format: 'gguf',
        formatLabel: 'GGUF',
        version: `v${version}`,
        headerLength,
        dataStart,
        alignment,
        totalParams,
        dtypeBreakdown,
        metadata,
        tensors,
        byteRegions,
        tokenizerTokens,
        tokenizerScores,
        editableMetadata: version >= 2,
      };
    } catch (err) {
      if (err instanceof RangeError && err.message === 'NEED_MORE_BYTES' && windowSize < blob.size) {
        windowSize = Math.min(blob.size, windowSize * 4);
        continue;
      }
      throw err;
    }
  }
}

function coerceGgufValue(rawStr: string, existing?: MetadataEntry): { typeId: number; value: unknown; elemTypeId?: number } {
  if (!existing || existing.ggufTypeId === undefined) {
    return { typeId: GGUF_TYPE_IDS.STRING, value: rawStr };
  }
  const t = existing.ggufTypeId;
  if (t === GGUF_TYPE_IDS.STRING) return { typeId: t, value: rawStr };
  if (t === GGUF_TYPE_IDS.BOOL) {
    return { typeId: t, value: ['true', '1', 'yes'].includes(rawStr.trim().toLowerCase()) };
  }
  if (
    t === GGUF_TYPE_IDS.UINT8 ||
    t === GGUF_TYPE_IDS.INT8 ||
    t === GGUF_TYPE_IDS.UINT16 ||
    t === GGUF_TYPE_IDS.INT16 ||
    t === GGUF_TYPE_IDS.UINT32 ||
    t === GGUF_TYPE_IDS.INT32 ||
    t === GGUF_TYPE_IDS.UINT64 ||
    t === GGUF_TYPE_IDS.INT64
  ) {
    const parsed = Number.parseInt(rawStr, 10);
    if (Number.isNaN(parsed)) throw new Error(`Value "${rawStr}" is not a valid integer for key "${existing.key}".`);
    return { typeId: t, value: parsed };
  }
  if (t === GGUF_TYPE_IDS.FLOAT32 || t === GGUF_TYPE_IDS.FLOAT64) {
    const parsed = Number.parseFloat(rawStr);
    if (Number.isNaN(parsed)) throw new Error(`Value "${rawStr}" is not a valid float for key "${existing.key}".`);
    return { typeId: t, value: parsed };
  }
  return { typeId: t, value: existing.value, elemTypeId: existing.ggufArrayElemTypeId };
}

export function planGgufClone(model: ParsedModel, edits: MetadataEditOp[]): {
  plan: ClonePlan;
  headerAndPadding: Uint8Array;
} {
  const versionNum = Number.parseInt(model.version.replace(/^v/i, ''), 10) || 3;
  const entries = model.metadata.map((m) => ({ ...m }));
  const changedKeys: string[] = [];

  for (const op of edits) {
    const idx = entries.findIndex((e) => e.key === op.key);
    if (op.deleted) {
      if (idx !== -1) {
        entries.splice(idx, 1);
        changedKeys.push(op.key);
      }
    } else if (idx !== -1) {
      const coerced = coerceGgufValue(op.value, entries[idx]);
      if (String(entries[idx].value) !== String(coerced.value)) {
        entries[idx] = {
          ...entries[idx],
          value: coerced.value,
          ggufTypeId: coerced.typeId,
          ggufArrayElemTypeId: coerced.elemTypeId,
        };
        changedKeys.push(op.key);
      }
    } else {
      entries.push({
        key: op.key,
        value: op.value,
        valueType: 'STRING',
        ggufTypeId: GGUF_TYPE_IDS.STRING,
        editable: true,
      });
      changedKeys.push(op.key);
    }
  }

  const w = new BinaryWriter();
  w.writeBytes(textEncoder.encode('GGUF'));
  w.writeU32(versionNum);
  w.writeU64(model.tensors.length);
  w.writeU64(entries.length);

  for (const entry of entries) {
    w.writeGgufString(entry.key);
    const tid = entry.ggufTypeId ?? GGUF_TYPE_IDS.STRING;
    w.writeU32(tid);
    writeGgufValue(w, tid, entry.value, entry.ggufArrayElemTypeId);
  }

  for (const t of model.tensors) {
    w.writeGgufString(t.name);
    w.writeU32(t.shape.length);
    for (const d of t.shape) w.writeU64(d);
    w.writeU32(t.ggmlTypeId ?? 0);
    w.writeU64(t.relativeOffset ?? 0);
  }

  const rawHeader = w.toUint8Array();
  const alignEntry = entries.find((e) => e.key === 'general.alignment');
  const alignment = typeof alignEntry?.value === 'number' && alignEntry.value > 0 ? alignEntry.value : model.alignment ?? 32;
  const newDataStart = alignOffset(rawHeader.byteLength, alignment);
  const padSize = newDataStart - rawHeader.byteLength;
  const headerAndPadding = new Uint8Array(newDataStart);
  headerAndPadding.set(rawHeader, 0);

  const payloadBytes = Math.max(0, model.fileSize - model.dataStart);
  const newFileSize = newDataStart + payloadBytes;

  return {
    headerAndPadding,
    plan: {
      oldHeaderLength: model.headerLength,
      newHeaderLength: rawHeader.byteLength,
      oldDataStart: model.dataStart,
      newDataStart,
      payloadBytes,
      newFileSize,
      alignment,
      deltaBytes: newFileSize - model.fileSize,
      changedKeys,
    },
  };
}

export function cloneGguf(originalBlob: Blob, model: ParsedModel, edits: MetadataEditOp[]): CloneOutput {
  const { plan, headerAndPadding } = planGgufClone(model, edits);
  const payloadSlice = originalBlob.slice(model.dataStart);
  const clonedBlob = new Blob([headerAndPadding as BlobPart, payloadSlice], { type: 'application/octet-stream' });
  const base = model.fileName.replace(/\.gguf$/i, '');
  return {
    blob: clonedBlob,
    suggestedFileName: `${base}_edited.gguf`,
    plan,
  };
}

// ---------------------------------------------------------------------------
// 3. ONNX Protobuf Wire-Format Parser (Zero External Dependencies)
// ---------------------------------------------------------------------------

const ONNX_DTYPE_MAP: Record<number, string> = {
  1: 'F32',
  2: 'U8',
  3: 'I8',
  4: 'U16',
  5: 'I16',
  6: 'I32',
  7: 'I64',
  9: 'BOOL',
  10: 'F16',
  11: 'F64',
  12: 'U32',
  13: 'U64',
  16: 'BF16',
};

class ProtoReader {
  private bytes: Uint8Array;
  private view: DataView;
  public pos = 0;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  public eof(): boolean {
    return this.pos >= this.bytes.byteLength;
  }

  public readVarint(): number {
    let result = 0n;
    let shift = 0n;
    while (this.pos < this.bytes.byteLength) {
      const b = BigInt(this.bytes[this.pos++]);
      result |= (b & 0x7fn) << shift;
      if ((b & 0x80n) === 0n) break;
      shift += 7n;
    }
    return Number(result);
  }

  public readTag(): { field: number; wire: number } {
    const tag = this.readVarint();
    return { field: tag >>> 3, wire: tag & 7 };
  }

  public readLengthDelimited(): Uint8Array {
    const len = this.readVarint();
    const slice = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  public readString(): string {
    return textDecoder.decode(this.readLengthDelimited());
  }

  public skip(wire: number): void {
    if (wire === 0) this.readVarint();
    else if (wire === 1) this.pos += 8;
    else if (wire === 2) {
      const len = this.readVarint();
      this.pos += len;
    } else if (wire === 5) this.pos += 4;
    else throw new Error(`Unsupported protobuf wire type: ${wire}`);
  }

  public readF32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
}

function parseOnnxValueInfo(bytes: Uint8Array): OnnxValueInfo {
  const r = new ProtoReader(bytes);
  let name = '';
  let dtype = 'UNKNOWN';
  const shape: (number | string)[] = [];

  while (!r.eof()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) {
      name = r.readString();
    } else if (field === 2 && wire === 2) {
      // TypeProto
      const tr = new ProtoReader(r.readLengthDelimited());
      while (!tr.eof()) {
        const tt = tr.readTag();
        if (tt.field === 1 && tt.wire === 2) {
          // TypeProto.Tensor
          const tensorR = new ProtoReader(tr.readLengthDelimited());
          while (!tensorR.eof()) {
            const tf = tensorR.readTag();
            if (tf.field === 1 && tf.wire === 0) {
              const dtId = tensorR.readVarint();
              dtype = ONNX_DTYPE_MAP[dtId] ?? `ONNX_${dtId}`;
            } else if (tf.field === 2 && tf.wire === 2) {
              // TensorShapeProto
              const sr = new ProtoReader(tensorR.readLengthDelimited());
              while (!sr.eof()) {
                const sf = sr.readTag();
                if (sf.field === 1 && sf.wire === 2) {
                  const dr = new ProtoReader(sr.readLengthDelimited());
                  let dimVal: number | string = '?';
                  while (!dr.eof()) {
                    const df = dr.readTag();
                    if (df.field === 1 && df.wire === 0) dimVal = dr.readVarint();
                    else if (df.field === 2 && df.wire === 2) dimVal = dr.readString();
                    else dr.skip(df.wire);
                  }
                  shape.push(dimVal);
                } else {
                  sr.skip(sf.wire);
                }
              }
            } else {
              tensorR.skip(tf.wire);
            }
          }
        } else {
          tr.skip(tt.wire);
        }
      }
    } else {
      r.skip(wire);
    }
  }
  return { name, dtype, shape };
}

function parseOnnxNode(bytes: Uint8Array, idx: number): OnnxNodeInfo {
  const r = new ProtoReader(bytes);
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';
  while (!r.eof()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) inputs.push(r.readString());
    else if (field === 2 && wire === 2) outputs.push(r.readString());
    else if (field === 3 && wire === 2) name = r.readString();
    else if (field === 4 && wire === 2) opType = r.readString();
    else r.skip(wire);
  }
  return { name: name || `${opType || 'Op'}_${idx}`, opType: opType || 'Unknown', inputs, outputs };
}

function parseOnnxTensorProto(bytes: Uint8Array): TensorRecord {
  const r = new ProtoReader(bytes);
  const shape: number[] = [];
  let dataType = 1;
  let name = '';
  let rawData: Uint8Array | undefined;
  const floatData: number[] = [];

  while (!r.eof()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 0) {
      shape.push(r.readVarint());
    } else if (field === 1 && wire === 2) {
      const pr = new ProtoReader(r.readLengthDelimited());
      while (!pr.eof()) shape.push(pr.readVarint());
    } else if (field === 2 && wire === 0) {
      dataType = r.readVarint();
    } else if (field === 4 && wire === 5) {
      floatData.push(r.readF32());
    } else if (field === 4 && wire === 2) {
      const packed = r.readLengthDelimited();
      const pv = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
      for (let i = 0; i + 4 <= packed.byteLength; i += 4) floatData.push(pv.getFloat32(i, true));
    } else if (field === 8 && wire === 2) {
      name = r.readString();
    } else if (field === 9 && wire === 2) {
      rawData = r.readLengthDelimited();
    } else {
      r.skip(wire);
    }
  }

  const dtype = ONNX_DTYPE_MAP[dataType] ?? `ONNX_${dataType}`;
  const numParams = prod(shape);
  let inlineBytes: Uint8Array | undefined = rawData ? new Uint8Array(rawData) : undefined;
  if (!inlineBytes && floatData.length > 0) {
    const ab = new ArrayBuffer(floatData.length * 4);
    const dv = new DataView(ab);
    floatData.forEach((v, i) => dv.setFloat32(i * 4, v, true));
    inlineBytes = new Uint8Array(ab);
  }
  const elemBytes = SAFETENSORS_DTYPE_BYTES[dtype] ?? 4;
  return {
    name: name || 'unnamed_initializer',
    dtype,
    shape,
    numParams,
    byteOffset: 0,
    byteLength: inlineBytes ? inlineBytes.byteLength : numParams * elemBytes,
    inlineBytes,
  };
}

export async function parseOnnx(blob: Blob, fileName: string): Promise<ParsedModel> {
  const MAX_PARSE_BYTES = 128 * 1024 * 1024;
  if (blob.size > MAX_PARSE_BYTES) {
    throw new Error(
      `This .onnx file is ${(blob.size / 1e6).toFixed(1)} MB. For multi-hundred-MB ONNX models with embedded weights, run: python3 model_inspector.py --inspect "${fileName}"`
    );
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const r = new ProtoReader(bytes);

  let irVersion = 0;
  let producerName = '';
  let producerVersion = '';
  let domain = '';
  let graphName = '';
  const opsets: { domain: string; version: number }[] = [];
  const metadata: MetadataEntry[] = [];
  const inputs: OnnxValueInfo[] = [];
  const outputs: OnnxValueInfo[] = [];
  const nodes: OnnxNodeInfo[] = [];
  const tensors: TensorRecord[] = [];

  while (!r.eof()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 0) {
      irVersion = r.readVarint();
    } else if (field === 2 && wire === 2) {
      producerName = r.readString();
    } else if (field === 3 && wire === 2) {
      producerVersion = r.readString();
    } else if (field === 4 && wire === 2) {
      domain = r.readString();
    } else if (field === 8 && wire === 2) {
      // OperatorSetIdProto
      const or = new ProtoReader(r.readLengthDelimited());
      let opDomain = 'ai.onnx';
      let opVer = 0;
      while (!or.eof()) {
        const ot = or.readTag();
        if (ot.field === 1 && ot.wire === 2) opDomain = or.readString() || 'ai.onnx';
        else if (ot.field === 2 && ot.wire === 0) opVer = or.readVarint();
        else or.skip(ot.wire);
      }
      opsets.push({ domain: opDomain, version: opVer });
    } else if (field === 14 && wire === 2) {
      // metadata_props: StringStringEntryProto
      const mr = new ProtoReader(r.readLengthDelimited());
      let k = '';
      let v = '';
      while (!mr.eof()) {
        const mt = mr.readTag();
        if (mt.field === 1 && mt.wire === 2) k = mr.readString();
        else if (mt.field === 2 && mt.wire === 2) v = mr.readString();
        else mr.skip(mt.wire);
      }
      if (k) metadata.push({ key: k, value: v, valueType: 'STRING', editable: false });
    } else if (field === 7 && wire === 2) {
      // GraphProto
      const gr = new ProtoReader(r.readLengthDelimited());
      while (!gr.eof()) {
        const gt = gr.readTag();
        if (gt.field === 1 && gt.wire === 2) {
          nodes.push(parseOnnxNode(gr.readLengthDelimited(), nodes.length));
        } else if (gt.field === 2 && gt.wire === 2) {
          graphName = gr.readString();
        } else if (gt.field === 5 && gt.wire === 2) {
          tensors.push(parseOnnxTensorProto(gr.readLengthDelimited()));
        } else if (gt.field === 11 && gt.wire === 2) {
          inputs.push(parseOnnxValueInfo(gr.readLengthDelimited()));
        } else if (gt.field === 12 && gt.wire === 2) {
          outputs.push(parseOnnxValueInfo(gr.readLengthDelimited()));
        } else {
          gr.skip(gt.wire);
        }
      }
    } else {
      r.skip(wire);
    }
  }

  if (irVersion === 0 && nodes.length === 0 && tensors.length === 0) {
    throw new Error('Could not decode valid ONNX ModelProto fields from this file.');
  }

  if (producerName) {
    metadata.unshift({
      key: 'onnx.producer',
      value: `${producerName} ${producerVersion}`.trim(),
      valueType: 'STRING',
      editable: false,
    });
  }
  if (opsets.length > 0) {
    metadata.unshift({
      key: 'onnx.opset_import',
      value: opsets.map((o) => `${o.domain}@v${o.version}`).join(', '),
      valueType: 'OPSET',
      editable: false,
    });
  }

  const { totalParams, dtypeBreakdown } = summarizeTensors(tensors);
  const onnxGraph: OnnxGraphData = {
    irVersion,
    producerName,
    producerVersion,
    domain,
    graphName: graphName || 'main_graph',
    opsets,
    inputs,
    outputs,
    nodes,
  };

  return {
    fileName,
    fileSize: blob.size,
    format: 'onnx',
    formatLabel: 'ONNX Protobuf',
    version: `IR v${irVersion}`,
    headerLength: blob.size,
    dataStart: 0,
    totalParams,
    dtypeBreakdown,
    metadata,
    tensors,
    byteRegions: [{ label: 'ONNX Protobuf Graph & Initializers', start: 0, end: blob.size, kind: 'header' }],
    onnxGraph,
    editableMetadata: false,
  };
}

// ---------------------------------------------------------------------------
// 4. Safe PyTorch .bin ZIP + Pickle Bytecode Disassembler (Zero Execution!)
// ---------------------------------------------------------------------------

interface ZipEntryRecord {
  name: string;
  method: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
}

const PYTORCH_STORAGE_DTYPE: Record<string, { dtype: string; elemBytes: number }> = {
  FloatStorage: { dtype: 'F32', elemBytes: 4 },
  DoubleStorage: { dtype: 'F64', elemBytes: 8 },
  HalfStorage: { dtype: 'F16', elemBytes: 2 },
  BFloat16Storage: { dtype: 'BF16', elemBytes: 2 },
  ByteStorage: { dtype: 'U8', elemBytes: 1 },
  CharStorage: { dtype: 'I8', elemBytes: 1 },
  ShortStorage: { dtype: 'I16', elemBytes: 2 },
  IntStorage: { dtype: 'I32', elemBytes: 4 },
  LongStorage: { dtype: 'I64', elemBytes: 8 },
  BoolStorage: { dtype: 'BOOL', elemBytes: 1 },
};

const SAFE_GLOBALS = new Set([
  'collections.OrderedDict',
  'torch._utils._rebuild_tensor_v2',
  'torch._utils._rebuild_tensor',
  'torch._utils._rebuild_parameter',
  'torch.FloatStorage',
  'torch.DoubleStorage',
  'torch.HalfStorage',
  'torch.BFloat16Storage',
  'torch.ByteStorage',
  'torch.CharStorage',
  'torch.ShortStorage',
  'torch.IntStorage',
  'torch.LongStorage',
  'torch.BoolStorage',
  'torch.Size',
  'builtins.slice',
  'builtins.dict',
  'builtins.list',
  'builtins.tuple',
]);

async function readZipDirectory(blob: Blob): Promise<ZipEntryRecord[]> {
  const tailSize = Math.min(blob.size, 65557);
  const tailOffset = blob.size - tailSize;
  const tailBuf = await blob.slice(tailOffset, blob.size).arrayBuffer();
  const tailView = new DataView(tailBuf);

  let eocdPos = -1;
  for (let i = tailBuf.byteLength - 22; i >= 0; i--) {
    if (tailView.getUint32(i, true) === 0x06054b50) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos === -1) {
    throw new Error(
      'File is not a valid PyTorch ZIP archive (End-Of-Central-Directory signature missing). Legacy raw pickle files are blocked for safety.'
    );
  }

  const cdEntries = tailView.getUint16(eocdPos + 10, true);
  const cdSize = tailView.getUint32(eocdPos + 12, true);
  const cdOffset = tailView.getUint32(eocdPos + 16, true);

  const cdBuf = await blob.slice(cdOffset, cdOffset + cdSize).arrayBuffer();
  const cdView = new DataView(cdBuf);
  const cdBytes = new Uint8Array(cdBuf);
  const entries: ZipEntryRecord[] = [];

  let pos = 0;
  for (let i = 0; i < cdEntries && pos + 46 <= cdBuf.byteLength; i++) {
    if (cdView.getUint32(pos, true) !== 0x02014b50) break;
    const method = cdView.getUint16(pos + 10, true);
    const compressedSize = cdView.getUint32(pos + 20, true);
    const uncompressedSize = cdView.getUint32(pos + 24, true);
    const nameLen = cdView.getUint16(pos + 28, true);
    const extraLen = cdView.getUint16(pos + 30, true);
    const commentLen = cdView.getUint16(pos + 32, true);
    const localHeaderOffset = cdView.getUint32(pos + 42, true);
    const name = textDecoder.decode(cdBytes.subarray(pos + 46, pos + 46 + nameLen));
    entries.push({ name, method, compressedSize, uncompressedSize, localHeaderOffset });
    pos += 46 + nameLen + extraLen + commentLen;
  }
  return entries;
}

async function extractZipEntrySlice(
  blob: Blob,
  entry: ZipEntryRecord,
  maxBytes?: number
): Promise<{ dataStart: number; bytes: Uint8Array }> {
  const lhBuf = await blob.slice(entry.localHeaderOffset, entry.localHeaderOffset + 30).arrayBuffer();
  const lhView = new DataView(lhBuf);
  if (lhView.getUint32(0, true) !== 0x04034b50) {
    throw new Error(`Invalid ZIP local header for "${entry.name}".`);
  }
  const nameLen = lhView.getUint16(26, true);
  const extraLen = lhView.getUint16(28, true);
  const dataStart = entry.localHeaderOffset + 30 + nameLen + extraLen;

  if (entry.method === 0) {
    const readLen = maxBytes !== undefined ? Math.min(entry.uncompressedSize, maxBytes) : entry.uncompressedSize;
    const raw = new Uint8Array(await blob.slice(dataStart, dataStart + readLen).arrayBuffer());
    return { dataStart, bytes: raw };
  }
  if (entry.method === 8 && typeof DecompressionStream !== 'undefined') {
    const compressed = blob.slice(dataStart, dataStart + entry.compressedSize);
    const ds = new DecompressionStream('deflate-raw');
    const decompressedBuf = await new Response(compressed.stream().pipeThrough(ds)).arrayBuffer();
    const all = new Uint8Array(decompressedBuf);
    return { dataStart, bytes: maxBytes !== undefined ? all.subarray(0, maxBytes) : all };
  }
  throw new Error(`Unsupported ZIP compression method ${entry.method} for entry "${entry.name}".`);
}

function disassemblePickleSafe(
  pklBytes: Uint8Array,
  prefix: string,
  entriesByName: Map<string, ZipEntryRecord>,
  dataOffsetByMember: Map<string, number>
): {
  tensors: TensorRecord[];
  audit: Omit<PickleAuditData, 'pickleEntry' | 'zipMembers'>;
} {
  const view = new DataView(pklBytes.buffer, pklBytes.byteOffset, pklBytes.byteLength);
  let pos = 0;

  const disassembly: PickleOpcodeLine[] = [];
  const importedMap = new Map<string, { module: string; name: string; safe: boolean }>();
  const suspiciousList: { module: string; name: string }[] = [];
  const tensors: TensorRecord[] = [];

  const stack: unknown[] = [];
  const memo = new Map<number, unknown>();
  const MARK = Symbol('MARK');

  const popToMark = (): unknown[] => {
    const out: unknown[] = [];
    while (stack.length > 0) {
      const top = stack.pop();
      if (top === MARK) break;
      out.push(top);
    }
    out.reverse();
    return out;
  };

  const readLine = (): string => {
    const start = pos;
    while (pos < pklBytes.byteLength && pklBytes[pos] !== 0x0a) pos++;
    const s = textDecoder.decode(pklBytes.subarray(start, pos));
    if (pos < pklBytes.byteLength && pklBytes[pos] === 0x0a) pos++;
    return s;
  };

  const registerGlobal = (mod: string, cls: string, offset: number, opName: string) => {
    const fq = `${mod}.${cls}`;
    const safe = SAFE_GLOBALS.has(fq);
    importedMap.set(fq, { module: mod, name: cls, safe });
    if (!safe && !suspiciousList.some((x) => x.module === mod && x.name === cls)) {
      suspiciousList.push({ module: mod, name: cls });
    }
    disassembly.push({ offset, opcode: opName, arg: `${mod} ${cls}`, suspicious: !safe });
    stack.push({ __global: true, module: mod, name: cls });
  };

  const recordTensor = (key: string, val: unknown) => {
    const t = val as {
      __tensor?: boolean;
      storageType?: string;
      storageKey?: string;
      storageOffset?: number;
      shape?: number[];
    };
    if (!t || !t.__tensor) return;
    const stInfo = PYTORCH_STORAGE_DTYPE[t.storageType ?? 'FloatStorage'] ?? { dtype: 'F32', elemBytes: 4 };
    const shape = t.shape ?? [];
    const numParams = prod(shape);
    const zipMember = `${prefix}data/${t.storageKey ?? ''}`;
    const baseOffset = dataOffsetByMember.get(zipMember) ?? 0;
    tensors.push({
      name: key,
      dtype: stInfo.dtype,
      shape,
      numParams,
      byteOffset: baseOffset + (t.storageOffset ?? 0) * stInfo.elemBytes,
      byteLength: numParams * stInfo.elemBytes,
      storageType: t.storageType,
      storageKey: t.storageKey,
      zipMember,
    });
  };

  while (pos < pklBytes.byteLength) {
    const opOffset = pos;
    const op = pklBytes[pos++];

    if (op === 0x80) {
      // PROTO
      const v = pklBytes[pos++];
      disassembly.push({ offset: opOffset, opcode: 'PROTO', arg: String(v) });
    } else if (op === 0x95) {
      // FRAME (8-byte uint64)
      const frameLen = Number(view.getBigUint64(pos, true));
      pos += 8;
      disassembly.push({ offset: opOffset, opcode: 'FRAME', arg: String(frameLen) });
    } else if (op === 0x8c) {
      // SHORT_BINUNICODE
      const len = pklBytes[pos++];
      const s = textDecoder.decode(pklBytes.subarray(pos, pos + len));
      pos += len;
      disassembly.push({ offset: opOffset, opcode: 'SHORT_BINUNICODE', arg: JSON.stringify(s) });
      stack.push(s);
    } else if (op === 0x58) {
      // BINUNICODE
      const len = view.getUint32(pos, true);
      pos += 4;
      const s = textDecoder.decode(pklBytes.subarray(pos, pos + len));
      pos += len;
      disassembly.push({ offset: opOffset, opcode: 'BINUNICODE', arg: JSON.stringify(s) });
      stack.push(s);
    } else if (op === 0x55) {
      // SHORT_BINSTRING
      const len = pklBytes[pos++];
      const s = textDecoder.decode(pklBytes.subarray(pos, pos + len));
      pos += len;
      disassembly.push({ offset: opOffset, opcode: 'SHORT_BINSTRING', arg: JSON.stringify(s) });
      stack.push(s);
    } else if (op === 0x4b) {
      // BININT1
      const v = pklBytes[pos++];
      disassembly.push({ offset: opOffset, opcode: 'BININT1', arg: String(v) });
      stack.push(v);
    } else if (op === 0x4d) {
      // BININT2
      const v = view.getUint16(pos, true);
      pos += 2;
      disassembly.push({ offset: opOffset, opcode: 'BININT2', arg: String(v) });
      stack.push(v);
    } else if (op === 0x4a) {
      // BININT
      const v = view.getInt32(pos, true);
      pos += 4;
      disassembly.push({ offset: opOffset, opcode: 'BININT', arg: String(v) });
      stack.push(v);
    } else if (op === 0x47) {
      // BINFLOAT
      const v = view.getFloat64(pos, false);
      pos += 8;
      disassembly.push({ offset: opOffset, opcode: 'BINFLOAT', arg: String(v) });
      stack.push(v);
    } else if (op === 0x4e) {
      // NONE
      disassembly.push({ offset: opOffset, opcode: 'NONE', arg: '' });
      stack.push(null);
    } else if (op === 0x88) {
      // NEWTRUE
      disassembly.push({ offset: opOffset, opcode: 'NEWTRUE', arg: '' });
      stack.push(true);
    } else if (op === 0x89) {
      // NEWFALSE
      disassembly.push({ offset: opOffset, opcode: 'NEWFALSE', arg: '' });
      stack.push(false);
    } else if (op === 0x28) {
      // MARK
      disassembly.push({ offset: opOffset, opcode: 'MARK', arg: '' });
      stack.push(MARK);
    } else if (op === 0x7d) {
      // EMPTY_DICT
      disassembly.push({ offset: opOffset, opcode: 'EMPTY_DICT', arg: '' });
      stack.push({});
    } else if (op === 0x5d) {
      // EMPTY_LIST
      disassembly.push({ offset: opOffset, opcode: 'EMPTY_LIST', arg: '' });
      stack.push([]);
    } else if (op === 0x29) {
      // EMPTY_TUPLE
      disassembly.push({ offset: opOffset, opcode: 'EMPTY_TUPLE', arg: '' });
      stack.push([]);
    } else if (op === 0x74) {
      // TUPLE
      disassembly.push({ offset: opOffset, opcode: 'TUPLE', arg: '' });
      stack.push(popToMark());
    } else if (op === 0x85) {
      // TUPLE1
      const a = stack.pop();
      disassembly.push({ offset: opOffset, opcode: 'TUPLE1', arg: '' });
      stack.push([a]);
    } else if (op === 0x86) {
      // TUPLE2
      const b = stack.pop();
      const a = stack.pop();
      disassembly.push({ offset: opOffset, opcode: 'TUPLE2', arg: '' });
      stack.push([a, b]);
    } else if (op === 0x87) {
      // TUPLE3
      const c = stack.pop();
      const b = stack.pop();
      const a = stack.pop();
      disassembly.push({ offset: opOffset, opcode: 'TUPLE3', arg: '' });
      stack.push([a, b, c]);
    } else if (op === 0x63) {
      // GLOBAL
      const mod = readLine();
      const cls = readLine();
      registerGlobal(mod, cls, opOffset, 'GLOBAL');
    } else if (op === 0x93) {
      // STACK_GLOBAL
      const cls = String(stack.pop() ?? '');
      const mod = String(stack.pop() ?? '');
      registerGlobal(mod, cls, opOffset, 'STACK_GLOBAL');
    } else if (op === 0x51) {
      // BINPERSID
      const pid = stack.pop();
      disassembly.push({ offset: opOffset, opcode: 'BINPERSID', arg: '' });
      stack.push({ __persid: true, value: pid });
    } else if (op === 0x71) {
      // BINPUT
      const idx = pklBytes[pos++];
      disassembly.push({ offset: opOffset, opcode: 'BINPUT', arg: String(idx) });
      if (stack.length > 0) memo.set(idx, stack[stack.length - 1]);
    } else if (op === 0x72) {
      // LONG_BINPUT
      const idx = view.getUint32(pos, true);
      pos += 4;
      disassembly.push({ offset: opOffset, opcode: 'LONG_BINPUT', arg: String(idx) });
      if (stack.length > 0) memo.set(idx, stack[stack.length - 1]);
    } else if (op === 0x94) {
      // MEMOIZE
      const idx = memo.size;
      disassembly.push({ offset: opOffset, opcode: 'MEMOIZE', arg: `-> ${idx}` });
      if (stack.length > 0) memo.set(idx, stack[stack.length - 1]);
    } else if (op === 0x68) {
      // BINGET
      const idx = pklBytes[pos++];
      disassembly.push({ offset: opOffset, opcode: 'BINGET', arg: String(idx) });
      stack.push(memo.get(idx));
    } else if (op === 0x6a) {
      // LONG_BINGET
      const idx = view.getUint32(pos, true);
      pos += 4;
      disassembly.push({ offset: opOffset, opcode: 'LONG_BINGET', arg: String(idx) });
      stack.push(memo.get(idx));
    } else if (op === 0x52) {
      // REDUCE
      const args = stack.pop() as unknown[];
      const fn = stack.pop() as { __global?: boolean; module?: string; name?: string } | undefined;
      disassembly.push({ offset: opOffset, opcode: 'REDUCE', arg: fn?.name ? `${fn.module}.${fn.name}()` : '' });
      if (fn?.__global && (fn.name === '_rebuild_tensor_v2' || fn.name === '_rebuild_tensor') && Array.isArray(args)) {
        const persid = args[0] as { __persid?: boolean; value?: unknown[] } | undefined;
        const storageOffset = typeof args[1] === 'number' ? args[1] : 0;
        const shape = Array.isArray(args[2]) ? args[2].map((d) => Number(d)) : [];
        let storageType = 'FloatStorage';
        let storageKey = '';
        if (persid?.__persid && Array.isArray(persid.value) && persid.value.length >= 4) {
          const stGlobal = persid.value[1] as { __global?: boolean; name?: string } | undefined;
          if (stGlobal?.name) storageType = stGlobal.name;
          storageKey = String(persid.value[2] ?? '');
        }
        stack.push({ __tensor: true, storageType, storageKey, storageOffset, shape });
      } else if (fn?.__global && fn.name === 'OrderedDict') {
        stack.push({});
      } else {
        stack.push({ __call: true, fn, args });
      }
    } else if (op === 0x73) {
      // SETITEM
      const val = stack.pop();
      const key = stack.pop();
      const target = stack[stack.length - 1];
      disassembly.push({ offset: opOffset, opcode: 'SETITEM', arg: typeof key === 'string' ? key : '' });
      if (target && typeof target === 'object' && typeof key === 'string') {
        (target as Record<string, unknown>)[key] = val;
        recordTensor(key, val);
      }
    } else if (op === 0x75) {
      // SETITEMS
      const items = popToMark();
      const target = stack[stack.length - 1];
      disassembly.push({ offset: opOffset, opcode: 'SETITEMS', arg: `${Math.floor(items.length / 2)} pairs` });
      if (target && typeof target === 'object') {
        for (let i = 0; i + 1 < items.length; i += 2) {
          const k = items[i];
          const v = items[i + 1];
          if (typeof k === 'string') {
            (target as Record<string, unknown>)[k] = v;
            recordTensor(k, v);
          }
        }
      }
    } else if (op === 0x61) {
      // APPEND
      const v = stack.pop();
      const target = stack[stack.length - 1];
      disassembly.push({ offset: opOffset, opcode: 'APPEND', arg: '' });
      if (Array.isArray(target)) target.push(v);
    } else if (op === 0x65) {
      // APPENDS
      const items = popToMark();
      const target = stack[stack.length - 1];
      disassembly.push({ offset: opOffset, opcode: 'APPENDS', arg: `${items.length} items` });
      if (Array.isArray(target)) target.push(...items);
    } else if (op === 0x30) {
      // POP
      stack.pop();
      disassembly.push({ offset: opOffset, opcode: 'POP', arg: '' });
    } else if (op === 0x2e) {
      // STOP
      disassembly.push({ offset: opOffset, opcode: 'STOP', arg: '' });
      break;
    } else {
      disassembly.push({ offset: opOffset, opcode: `OP_0x${op.toString(16).padStart(2, '0')}`, arg: '' });
    }
  }

  // Silence unused map warning if no tensors resolved offsets
  void entriesByName;

  return {
    tensors,
    audit: {
      opcodeCount: disassembly.length,
      importedGlobals: Array.from(importedMap.values()),
      suspiciousGlobals: suspiciousList,
      disassembly,
    },
  };
}

export async function parsePytorchBin(blob: Blob, fileName: string): Promise<ParsedModel> {
  const entries = await readZipDirectory(blob);
  const pklEntry = entries.find((e) => e.name.endsWith('data.pkl'));
  if (!pklEntry) {
    throw new Error('ZIP archive does not contain a data.pkl entry.');
  }

  const prefix = pklEntry.name.slice(0, pklEntry.name.length - 'data.pkl'.length);
  const { bytes: pklBytes } = await extractZipEntrySlice(blob, pklEntry);

  const entriesByName = new Map<string, ZipEntryRecord>();
  const dataOffsetByMember = new Map<string, number>();
  for (const e of entries) {
    entriesByName.set(e.name, e);
    if (e.name.startsWith(`${prefix}data/`) && e.method === 0) {
      const lhBuf = await blob.slice(e.localHeaderOffset, e.localHeaderOffset + 30).arrayBuffer();
      const lhView = new DataView(lhBuf);
      const nameLen = lhView.getUint16(26, true);
      const extraLen = lhView.getUint16(28, true);
      dataOffsetByMember.set(e.name, e.localHeaderOffset + 30 + nameLen + extraLen);
    }
  }

  const { tensors, audit } = disassemblePickleSafe(pklBytes, prefix, entriesByName, dataOffsetByMember);
  const { totalParams, dtypeBreakdown } = summarizeTensors(tensors);

  const pickleAudit: PickleAuditData = {
    pickleEntry: pklEntry.name,
    zipMembers: entries.map((e) => ({
      name: e.name,
      compressedSize: e.compressedSize,
      uncompressedSize: e.uncompressedSize,
      method: e.method,
    })),
    ...audit,
  };

  const metadata: MetadataEntry[] = [
    { key: 'archive.pickle_entry', value: pklEntry.name, valueType: 'STRING', editable: false },
    { key: 'archive.zip_members', value: entries.length, valueType: 'UINT32', editable: false },
    { key: 'pickle.opcode_count', value: audit.opcodeCount, valueType: 'UINT32', editable: false },
    { key: 'security.code_executed', value: false, valueType: 'BOOL', editable: false },
    {
      key: 'security.suspicious_globals',
      value:
        audit.suspiciousGlobals.length === 0
          ? 'None detected (standard PyTorch storage globals only)'
          : audit.suspiciousGlobals.map((g) => `${g.module}.${g.name}`).join(', '),
      valueType: 'AUDIT',
      editable: false,
    },
  ];

  return {
    fileName,
    fileSize: blob.size,
    format: 'pytorch-bin',
    formatLabel: 'PyTorch Archive (Safe Disassembly)',
    version: 'ZIP + Pickle',
    headerLength: pklBytes.byteLength,
    dataStart: pklEntry.localHeaderOffset,
    totalParams,
    dtypeBreakdown,
    metadata,
    tensors,
    byteRegions: [
      { label: `Pickle Bytecode (${pklEntry.name})`, start: 0, end: pklBytes.byteLength, kind: 'header' },
      { label: 'ZIP Storage Blobs & Central Directory', start: pklBytes.byteLength, end: blob.size, kind: 'archive' },
    ],
    pickleAudit,
    editableMetadata: false,
  };
}

// ---------------------------------------------------------------------------
// Unified Entry Points: Parse, Sample Weights, & Non-Destructive Clone
// ---------------------------------------------------------------------------

export async function parseModelFile(blob: Blob, fileName: string): Promise<ParsedModel> {
  const format = await detectModelFormat(blob, fileName);
  if (format === 'safetensors') return parseSafetensors(blob, fileName);
  if (format === 'gguf') return parseGguf(blob, fileName);
  if (format === 'onnx') return parseOnnx(blob, fileName);
  return parsePytorchBin(blob, fileName);
}

export async function sampleTensorWeights(
  blob: Blob,
  model: ParsedModel,
  layerName: string,
  count = 20
): Promise<WeightSample> {
  const tensor = model.tensors.find((t) => t.name === layerName);
  if (!tensor) {
    throw new Error(`Layer "${layerName}" was not found in ${model.fileName}.`);
  }

  let raw: Uint8Array;
  if (model.format === 'onnx') {
    if (!tensor.inlineBytes || tensor.inlineBytes.byteLength === 0) {
      throw new Error(`ONNX initializer "${layerName}" uses external data or has no inline bytes.`);
    }
    const elemSize = SAFETENSORS_DTYPE_BYTES[tensor.dtype] ?? 4;
    raw = tensor.inlineBytes.subarray(0, Math.min(tensor.inlineBytes.byteLength, count * elemSize));
  } else if (model.format === 'pytorch-bin') {
    const entries = await readZipDirectory(blob);
    const member = entries.find((e) => e.name === tensor.zipMember);
    if (!member) {
      throw new Error(`Storage entry "${tensor.zipMember}" not found in ZIP archive.`);
    }
    const elemSize = SAFETENSORS_DTYPE_BYTES[tensor.dtype] ?? 4;
    const needed = Math.min(tensor.byteLength, count * elemSize);
    const { bytes } = await extractZipEntrySlice(blob, member, needed);
    raw = bytes;
  } else if (model.format === 'gguf') {
    const qinfo = GGML_QUANT_TYPES[tensor.ggmlTypeId ?? 0] ?? { name: tensor.dtype, blockSize: 1, bytesPerBlock: 4 };
    const blocksNeeded = Math.max(1, Math.ceil(count / qinfo.blockSize));
    const readBytes = Math.min(tensor.byteLength, blocksNeeded * qinfo.bytesPerBlock);
    raw = new Uint8Array(await blob.slice(tensor.byteOffset, tensor.byteOffset + readBytes).arrayBuffer());
  } else {
    const elemSize = SAFETENSORS_DTYPE_BYTES[tensor.dtype] ?? 4;
    const readBytes = Math.min(tensor.byteLength, count * elemSize);
    raw = new Uint8Array(await blob.slice(tensor.byteOffset, tensor.byteOffset + readBytes).arrayBuffer());
  }

  const values = decodeNumericSlice(raw, tensor.dtype, count);
  return {
    layer: tensor.name,
    dtype: tensor.dtype,
    shape: tensor.shape,
    byteOffset: tensor.byteOffset,
    bytesRead: raw.byteLength,
    rawHex: bytesToHex(raw, 32),
    values,
    stats: computeSampleStats(values),
  };
}

export function planModelClone(model: ParsedModel, edits: MetadataEditOp[]): ClonePlan {
  if (model.format === 'safetensors') {
    return planSafetensorsClone(model, edits).plan;
  }
  if (model.format === 'gguf') {
    return planGgufClone(model, edits).plan;
  }
  throw new Error(`Non-destructive metadata cloning is supported for .safetensors and .gguf files.`);
}

export function cloneModelWithEdits(
  originalBlob: Blob,
  model: ParsedModel,
  edits: MetadataEditOp[]
): CloneOutput {
  if (model.format === 'safetensors') return cloneSafetensors(originalBlob, model, edits);
  if (model.format === 'gguf') return cloneGguf(originalBlob, model, edits);
  throw new Error(`Non-destructive metadata cloning is supported for .safetensors and .gguf files.`);
}

export function buildTextDump(model: ParsedModel, asJson = false): string {
  const payload: Record<string, unknown> = {
    fileName: model.fileName,
    format: model.formatLabel,
    version: model.version,
    fileSizeBytes: model.fileSize,
    headerLengthBytes: model.headerLength,
    dataStartByte: model.dataStart,
    totalParameters: model.totalParams,
    dtypeBreakdown: model.dtypeBreakdown,
    metadata: Object.fromEntries(model.metadata.map((m) => [m.key, m.value])),
    tensors: model.tensors.map((t) => ({
      name: t.name,
      dtype: t.dtype,
      shape: t.shape,
      numParams: t.numParams,
      byteOffset: t.byteOffset,
      byteLength: t.byteLength,
    })),
  };

  if (model.onnxGraph) {
    payload.onnxGraph = model.onnxGraph;
  }
  if (model.pickleAudit) {
    payload.pickleAudit = {
      pickleEntry: model.pickleAudit.pickleEntry,
      opcodeCount: model.pickleAudit.opcodeCount,
      importedGlobals: model.pickleAudit.importedGlobals,
      suspiciousGlobals: model.pickleAudit.suspiciousGlobals,
      disassembly: model.pickleAudit.disassembly.map((d) => `${d.offset}: ${d.opcode} ${d.arg}`.trim()),
    };
  }

  if (asJson) {
    return JSON.stringify(payload, null, 2);
  }

  const lines: string[] = [
    `MODEL FULL TRANSPARENT DUMP: ${model.fileName}`,
    `Format           : ${model.formatLabel} (${model.version})`,
    `File Size        : ${model.fileSize.toLocaleString('en-US')} bytes`,
    `Header Length    : ${model.headerLength.toLocaleString('en-US')} bytes (data @ ${model.dataStart})`,
    `Total Parameters : ${model.totalParams.toLocaleString('en-US')}`,
    '',
    '=== METADATA & EMBEDDED CONFIGURATION ===',
    JSON.stringify(payload.metadata, null, 2),
    '',
    '=== TENSOR INVENTORY ===',
    ...model.tensors.map(
      (t) => `${t.name}\t${t.dtype}\t[${t.shape.join('x')}]\toffset=${t.byteOffset}\tbytes=${t.byteLength}`
    ),
  ];

  if (model.pickleAudit) {
    lines.push('', '=== SAFE PICKLE BYTECODE DISASSEMBLY (ZERO EXECUTION) ===');
    lines.push(...model.pickleAudit.disassembly.map((d) => `${String(d.offset).padStart(5, ' ')}: ${d.opcode} ${d.arg}`.trimEnd()));
  }
  if (model.onnxGraph) {
    lines.push('', '=== ONNX COMPUTATION GRAPH ===', JSON.stringify(model.onnxGraph, null, 2));
  }
  return lines.join('\n');
}
