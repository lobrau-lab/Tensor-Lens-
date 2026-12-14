export type ModelFormat = 'safetensors' | 'gguf' | 'onnx' | 'pytorch-bin';

export type GgufValueType =
  | 'UINT8'
  | 'INT8'
  | 'UINT16'
  | 'INT16'
  | 'UINT32'
  | 'INT32'
  | 'FLOAT32'
  | 'BOOL'
  | 'STRING'
  | 'ARRAY'
  | 'UINT64'
  | 'INT64'
  | 'FLOAT64';

export interface MetadataEntry {
  key: string;
  value: unknown;
  valueType: string;
  ggufTypeId?: number;
  ggufArrayElemTypeId?: number;
  editable: boolean;
}

export interface TensorRecord {
  name: string;
  dtype: string;
  shape: number[];
  numParams: number;
  byteOffset: number;
  byteLength: number;
  relativeOffset?: number;
  ggmlTypeId?: number;
  storageType?: string;
  storageKey?: string;
  zipMember?: string;
  inlineBytes?: Uint8Array;
}

export interface ByteRegion {
  label: string;
  start: number;
  end: number;
  kind: 'magic' | 'header' | 'padding' | 'tensors' | 'archive';
}

export interface OnnxValueInfo {
  name: string;
  dtype: string;
  shape: (number | string)[];
}

export interface OnnxNodeInfo {
  name: string;
  opType: string;
  inputs: string[];
  outputs: string[];
}

export interface OnnxGraphData {
  irVersion: number;
  producerName: string;
  producerVersion: string;
  domain: string;
  graphName: string;
  opsets: { domain: string; version: number }[];
  inputs: OnnxValueInfo[];
  outputs: OnnxValueInfo[];
  nodes: OnnxNodeInfo[];
}

export interface PickleOpcodeLine {
  offset: number;
  opcode: string;
  arg: string;
  suspicious?: boolean;
}

export interface PickleAuditData {
  pickleEntry: string;
  zipMembers: { name: string; compressedSize: number; uncompressedSize: number; method: number }[];
  opcodeCount: number;
  importedGlobals: { module: string; name: string; safe: boolean }[];
  suspiciousGlobals: { module: string; name: string }[];
  disassembly: PickleOpcodeLine[];
}

export interface ParsedModel {
  fileName: string;
  fileSize: number;
  format: ModelFormat;
  formatLabel: string;
  version: string;
  headerLength: number;
  dataStart: number;
  alignment?: number;
  totalParams: number;
  dtypeBreakdown: Record<string, number>;
  metadata: MetadataEntry[];
  rawHeaderJson?: Record<string, unknown>;
  tensors: TensorRecord[];
  byteRegions: ByteRegion[];
  tokenizerTokens?: string[];
  tokenizerScores?: number[];
  onnxGraph?: OnnxGraphData;
  pickleAudit?: PickleAuditData;
  editableMetadata: boolean;
}

export interface WeightSample {
  layer: string;
  dtype: string;
  shape: number[];
  byteOffset: number;
  bytesRead: number;
  rawHex: string;
  values: number[];
  stats: {
    min: number;
    max: number;
    mean: number;
    std: number;
  };
}

export interface MetadataEditOp {
  key: string;
  value: string;
  deleted?: boolean;
}

export interface ClonePlan {
  oldHeaderLength: number;
  newHeaderLength: number;
  oldDataStart: number;
  newDataStart: number;
  payloadBytes: number;
  newFileSize: number;
  alignment: number;
  deltaBytes: number;
  changedKeys: string[];
}

export interface CloneOutput {
  blob: Blob;
  suggestedFileName: string;
  plan: ClonePlan;
}
