import { float32ToBfloat16, float32ToFloat16 } from './numeric';
import { GGUF_TYPE_IDS } from './parsers';
import type { ModelFormat } from './types';

const encoder = new TextEncoder();

export interface SampleFixtureMeta {
  id: string;
  fileName: string;
  format: ModelFormat;
  label: string;
  subtitle: string;
  build: () => Blob;
}

function deterministicWeight(seed: number, idx: number, scale = 0.08): number {
  const x = Math.sin(seed * 12.9898 + idx * 78.233) * 43758.5453;
  const frac = x - Math.floor(x);
  return Number(((frac * 2 - 1) * scale).toFixed(6));
}

function encodeF32Array(count: number, seed: number): Uint8Array {
  const buf = new ArrayBuffer(count * 4);
  const view = new DataView(buf);
  for (let i = 0; i < count; i++) {
    view.setFloat32(i * 4, deterministicWeight(seed, i, 0.14), true);
  }
  return new Uint8Array(buf);
}

function encodeF16Array(count: number, seed: number): Uint8Array {
  const buf = new ArrayBuffer(count * 2);
  const view = new DataView(buf);
  for (let i = 0; i < count; i++) {
    view.setUint16(i * 2, float32ToFloat16(deterministicWeight(seed, i, 0.12)), true);
  }
  return new Uint8Array(buf);
}

function encodeBF16Array(count: number, seed: number): Uint8Array {
  const buf = new ArrayBuffer(count * 2);
  const view = new DataView(buf);
  for (let i = 0; i < count; i++) {
    view.setUint16(i * 2, float32ToBfloat16(deterministicWeight(seed, i, 0.18)), true);
  }
  return new Uint8Array(buf);
}

function encodeQ8_0Blocks(numElements: number, seed: number): Uint8Array {
  const blocks = Math.ceil(numElements / 32);
  const buf = new ArrayBuffer(blocks * 34);
  const view = new DataView(buf);
  for (let b = 0; b < blocks; b++) {
    const base = b * 34;
    const scale = 0.0045 + (b % 5) * 0.0012;
    view.setUint16(base, float32ToFloat16(scale), true);
    for (let i = 0; i < 32; i++) {
      const w = deterministicWeight(seed + b, i, 0.45);
      const q = Math.max(-127, Math.min(127, Math.round(w / scale)));
      view.setInt8(base + 2 + i, q);
    }
  }
  return new Uint8Array(buf);
}

function encodeQ4_0Blocks(numElements: number, seed: number): Uint8Array {
  const blocks = Math.ceil(numElements / 32);
  const buf = new ArrayBuffer(blocks * 18);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  for (let b = 0; b < blocks; b++) {
    const base = b * 18;
    const scale = 0.032 + (b % 3) * 0.008;
    view.setUint16(base, float32ToFloat16(scale), true);
    for (let i = 0; i < 16; i++) {
      const lo = Math.max(0, Math.min(15, Math.round(deterministicWeight(seed + b, i, 0.22) / scale) + 8));
      const hi = Math.max(0, Math.min(15, Math.round(deterministicWeight(seed + b, i + 16, 0.22) / scale) + 8));
      bytes[base + 2 + i] = (hi << 4) | lo;
    }
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// 1. Authentic .safetensors Binary Fixture
// ---------------------------------------------------------------------------

export function buildSampleSafetensors(): Blob {
  const specs: { name: string; dtype: 'F32' | 'F16' | 'BF16'; shape: number[]; seed: number }[] = [
    { name: 'model.embed_tokens.weight', dtype: 'BF16', shape: [64, 32], seed: 11 },
    { name: 'model.layers.0.input_layernorm.weight', dtype: 'F32', shape: [32], seed: 12 },
    { name: 'model.layers.0.self_attn.q_proj.weight', dtype: 'BF16', shape: [32, 32], seed: 13 },
    { name: 'model.layers.0.self_attn.k_proj.weight', dtype: 'BF16', shape: [16, 32], seed: 14 },
    { name: 'model.layers.0.self_attn.v_proj.weight', dtype: 'BF16', shape: [16, 32], seed: 15 },
    { name: 'model.layers.0.self_attn.o_proj.weight', dtype: 'BF16', shape: [32, 32], seed: 16 },
    { name: 'model.layers.0.mlp.gate_proj.weight', dtype: 'F16', shape: [64, 32], seed: 17 },
    { name: 'model.layers.0.mlp.up_proj.weight', dtype: 'F16', shape: [64, 32], seed: 18 },
    { name: 'model.layers.0.mlp.down_proj.weight', dtype: 'F16', shape: [32, 64], seed: 19 },
    { name: 'model.layers.0.post_attention_layernorm.weight', dtype: 'F32', shape: [32], seed: 20 },
    { name: 'model.norm.weight', dtype: 'F32', shape: [32], seed: 21 },
    { name: 'lm_head.weight', dtype: 'BF16', shape: [64, 32], seed: 22 },
  ];

  const header: Record<string, unknown> = {
    __metadata__: {
      format: 'pt',
      architecture: 'Qwen2ForCausalLM',
      model_name: 'Qwen2.5-0.5B-Instruct (Sample Slice)',
      license: 'apache-2.0',
      context_length: '32768',
      rope_theta: '1000000.0',
      hidden_act: 'silu',
      vocab_size: '151936',
      created_by: 'safetensors 0.4.5',
    },
  };

  const payloadParts: Uint8Array[] = [];
  let cursor = 0;

  for (const s of specs) {
    const count = s.shape.reduce((a, b) => a * b, 1);
    const bytes =
      s.dtype === 'F32'
        ? encodeF32Array(count, s.seed)
        : s.dtype === 'F16'
          ? encodeF16Array(count, s.seed)
          : encodeBF16Array(count, s.seed);
    header[s.name] = {
      dtype: s.dtype,
      shape: s.shape,
      data_offsets: [cursor, cursor + bytes.byteLength],
    };
    payloadParts.push(bytes);
    cursor += bytes.byteLength;
  }

  const rawJson = encoder.encode(JSON.stringify(header));
  const padLen = (8 - (rawJson.byteLength % 8)) % 8;
  const headerBytes = new Uint8Array(rawJson.byteLength + padLen);
  headerBytes.set(rawJson, 0);
  headerBytes.fill(0x20, rawJson.byteLength);

  const lenBuf = new ArrayBuffer(8);
  new DataView(lenBuf).setBigUint64(0, BigInt(headerBytes.byteLength), true);

  return new Blob([lenBuf, headerBytes as BlobPart, ...(payloadParts as BlobPart[])], {
    type: 'application/octet-stream',
  });
}

// ---------------------------------------------------------------------------
// 2. Authentic GGUF v3 Binary Fixture (with Embedded Tokenizer Vocabulary)
// ---------------------------------------------------------------------------

const SAMPLE_VOCAB_TOKENS = [
  '<|begin_of_text|>', '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>',
  '<|eot_id|>', '<|python_tag|>', '<unk>', '<s>', '</s>', '\n', ' ', '!', '"', '#', '$', '%',
  '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
  ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'Ġthe', 'Ġof', 'Ġand', 'Ġto', 'Ġin',
  'Ġa', 'Ġis', 'Ġthat', 'Ġfor', 'Ġit', 'Ġwith', 'Ġas', 'Ġwas', 'Ġon', 'Ġare', 'Ġbe', 'Ġthis', 'Ġby',
  'Ġfrom', 'Ġat', 'Ġor', 'Ġan', 'Ġmodel', 'Ġtensor', 'Ġweight', 'Ġlayer', 'Ġattention', 'Ġtransformer',
  'Ġtoken', 'Ġcontext', 'Ġmatrix', 'Ġvector', 'Ġfloat', 'Ġquant', 'Ġheader', 'Ġoffset', 'Ġmetadata',
  'Ġmemory', 'Ġbinary', 'Ġformat', 'Ġinspect', 'Ġdecode', 'Ġsystem', 'Ġuser', 'Ġassistant', 'Ġprompt',
  'Ġresponse', 'Ġfunction', 'Ġreturn', 'Ġimport', 'Ġstruct', 'Ġjson', 'Ġbytes', 'Ġaligned', 'Ġpadding',
  'Ġvocabulary', 'Ġembedding', 'Ġhidden', 'Ġprojection', 'Ġnormalization', 'Ġsoftmax', 'Ġresidual',
];

export function buildSampleGguf(): Blob {
  const chunks: Uint8Array[] = [];
  let totalLen = 0;
  const push = (u: Uint8Array) => {
    chunks.push(u);
    totalLen += u.byteLength;
  };
  const pushU32 = (v: number) => {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, v, true);
    push(new Uint8Array(b));
  };
  const pushF32 = (v: number) => {
    const b = new ArrayBuffer(4);
    new DataView(b).setFloat32(0, v, true);
    push(new Uint8Array(b));
  };
  const pushU64 = (v: number) => {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigUint64(0, BigInt(v), true);
    push(new Uint8Array(b));
  };
  const pushStr = (s: string) => {
    const b = encoder.encode(s);
    pushU64(b.byteLength);
    push(b);
  };

  const kvPairs: { key: string; type: number; write: () => void }[] = [
    { key: 'general.architecture', type: GGUF_TYPE_IDS.STRING, write: () => pushStr('llama') },
    { key: 'general.name', type: GGUF_TYPE_IDS.STRING, write: () => pushStr('Llama-3.2-1B-Instruct-Q8_0 (Sample)') },
    { key: 'general.author', type: GGUF_TYPE_IDS.STRING, write: () => pushStr('Meta AI / Community GGUF') },
    { key: 'general.license', type: GGUF_TYPE_IDS.STRING, write: () => pushStr('llama3.2') },
    { key: 'general.file_type', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(7) },
    { key: 'general.quantization_version', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(2) },
    { key: 'general.alignment', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(32) },
    { key: 'llama.context_length', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(131072) },
    { key: 'llama.embedding_length', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(2048) },
    { key: 'llama.block_count', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(16) },
    { key: 'llama.feed_forward_length', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(8192) },
    { key: 'llama.attention.head_count', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(32) },
    { key: 'llama.attention.head_count_kv', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(8) },
    { key: 'llama.attention.layer_norm_rms_epsilon', type: GGUF_TYPE_IDS.FLOAT32, write: () => pushF32(1e-5) },
    { key: 'llama.rope.freq_base', type: GGUF_TYPE_IDS.FLOAT32, write: () => pushF32(500000.0) },
    { key: 'tokenizer.ggml.model', type: GGUF_TYPE_IDS.STRING, write: () => pushStr('gpt2') },
    { key: 'tokenizer.ggml.bos_token_id', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(0) },
    { key: 'tokenizer.ggml.eos_token_id', type: GGUF_TYPE_IDS.UINT32, write: () => pushU32(1) },
    {
      key: 'tokenizer.ggml.tokens',
      type: GGUF_TYPE_IDS.ARRAY,
      write: () => {
        pushU32(GGUF_TYPE_IDS.STRING);
        pushU64(SAMPLE_VOCAB_TOKENS.length);
        for (const tok of SAMPLE_VOCAB_TOKENS) pushStr(tok);
      },
    },
    {
      key: 'tokenizer.ggml.scores',
      type: GGUF_TYPE_IDS.ARRAY,
      write: () => {
        pushU32(GGUF_TYPE_IDS.FLOAT32);
        pushU64(SAMPLE_VOCAB_TOKENS.length);
        for (let i = 0; i < SAMPLE_VOCAB_TOKENS.length; i++) {
          pushF32(Number((-Math.log(i + 2)).toFixed(4)));
        }
      },
    },
  ];

  const tensorSpecs: { name: string; dims: number[]; ggmlType: number; data: Uint8Array }[] = [
    { name: 'token_embd.weight', dims: [64, 32], ggmlType: 8, data: encodeQ8_0Blocks(64 * 32, 101) },
    { name: 'blk.0.attn_norm.weight', dims: [64], ggmlType: 0, data: encodeF32Array(64, 102) },
    { name: 'blk.0.attn_q.weight', dims: [64, 64], ggmlType: 8, data: encodeQ8_0Blocks(64 * 64, 103) },
    { name: 'blk.0.attn_k.weight', dims: [64, 32], ggmlType: 2, data: encodeQ4_0Blocks(64 * 32, 104) },
    { name: 'blk.0.attn_v.weight', dims: [64, 32], ggmlType: 2, data: encodeQ4_0Blocks(64 * 32, 105) },
    { name: 'blk.0.attn_output.weight', dims: [64, 64], ggmlType: 8, data: encodeQ8_0Blocks(64 * 64, 106) },
    { name: 'blk.0.ffn_norm.weight', dims: [64], ggmlType: 0, data: encodeF32Array(64, 107) },
    { name: 'blk.0.ffn_gate.weight', dims: [64, 128], ggmlType: 2, data: encodeQ4_0Blocks(64 * 128, 108) },
    { name: 'blk.0.ffn_up.weight', dims: [64, 128], ggmlType: 2, data: encodeQ4_0Blocks(64 * 128, 109) },
    { name: 'blk.0.ffn_down.weight', dims: [128, 64], ggmlType: 8, data: encodeQ8_0Blocks(128 * 64, 110) },
    { name: 'output_norm.weight', dims: [64], ggmlType: 0, data: encodeF32Array(64, 111) },
    { name: 'output.weight', dims: [64, 32], ggmlType: 1, data: encodeF16Array(64 * 32, 112) },
  ];

  // Calculate 32-byte aligned relative offsets for tensor payloads
  const alignedRelOffsets: number[] = [];
  const alignedDataChunks: Uint8Array[] = [];
  let dataCursor = 0;
  for (const t of tensorSpecs) {
    const rem = dataCursor % 32;
    if (rem !== 0) {
      const pad = 32 - rem;
      alignedDataChunks.push(new Uint8Array(pad));
      dataCursor += pad;
    }
    alignedRelOffsets.push(dataCursor);
    alignedDataChunks.push(t.data);
    dataCursor += t.data.byteLength;
  }

  // Write GGUF header
  push(encoder.encode('GGUF'));
  pushU32(3); // GGUF v3
  pushU64(tensorSpecs.length);
  pushU64(kvPairs.length);

  for (const kv of kvPairs) {
    pushStr(kv.key);
    pushU32(kv.type);
    kv.write();
  }

  for (let i = 0; i < tensorSpecs.length; i++) {
    const t = tensorSpecs[i];
    pushStr(t.name);
    pushU32(t.dims.length);
    for (const d of t.dims) pushU64(d);
    pushU32(t.ggmlType);
    pushU64(alignedRelOffsets[i]);
  }

  // Alignment padding between header end and tensor payload start
  const rem = totalLen % 32;
  if (rem !== 0) {
    push(new Uint8Array(32 - rem));
  }

  return new Blob([...(chunks as BlobPart[]), ...(alignedDataChunks as BlobPart[])], {
    type: 'application/octet-stream',
  });
}

// ---------------------------------------------------------------------------
// 3. Authentic ONNX IR v9 Protobuf Binary Fixture
// ---------------------------------------------------------------------------

function encodeVarint(v: number): Uint8Array {
  const out: number[] = [];
  let n = BigInt(v);
  while (n >= 0x80n) {
    out.push(Number((n & 0x7fn) | 0x80n));
    n >>= 7n;
  }
  out.push(Number(n));
  return new Uint8Array(out);
}

function pbFieldVarint(field: number, val: number): Uint8Array {
  const tag = encodeVarint((field << 3) | 0);
  const body = encodeVarint(val);
  const out = new Uint8Array(tag.length + body.length);
  out.set(tag, 0);
  out.set(body, tag.length);
  return out;
}

function pbFieldBytes(field: number, payload: Uint8Array): Uint8Array {
  const tag = encodeVarint((field << 3) | 2);
  const len = encodeVarint(payload.byteLength);
  const out = new Uint8Array(tag.length + len.length + payload.byteLength);
  out.set(tag, 0);
  out.set(len, tag.length);
  out.set(payload, tag.length + len.length);
  return out;
}

function pbFieldString(field: number, s: string): Uint8Array {
  return pbFieldBytes(field, encoder.encode(s));
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

function buildOnnxValueInfoProto(name: string, elemType: number, dims: (number | string)[]): Uint8Array {
  const dimFields = dims.map((d) =>
    pbFieldBytes(1, typeof d === 'number' ? pbFieldVarint(1, d) : pbFieldString(2, d))
  );
  const shapeProto = concatBytes(dimFields);
  const tensorTypeProto = concatBytes([pbFieldVarint(1, elemType), pbFieldBytes(2, shapeProto)]);
  const typeProto = pbFieldBytes(1, tensorTypeProto);
  return concatBytes([pbFieldString(1, name), pbFieldBytes(2, typeProto)]);
}

function buildOnnxNodeProto(name: string, opType: string, inputs: string[], outputs: string[]): Uint8Array {
  return concatBytes([
    ...inputs.map((i) => pbFieldString(1, i)),
    ...outputs.map((o) => pbFieldString(2, o)),
    pbFieldString(3, name),
    pbFieldString(4, opType),
  ]);
}

function buildOnnxInitializerProto(name: string, elemType: number, dims: number[], rawData: Uint8Array): Uint8Array {
  return concatBytes([
    ...dims.map((d) => pbFieldVarint(1, d)),
    pbFieldVarint(2, elemType),
    pbFieldString(8, name),
    pbFieldBytes(9, rawData),
  ]);
}

export function buildSampleOnnx(): Blob {
  const nodes = [
    buildOnnxNodeProto('Conv_0', 'Conv', ['input_features', 'encoder.conv1.weight', 'encoder.conv1.bias'], ['conv1_out']),
    buildOnnxNodeProto('Gelu_1', 'Gelu', ['conv1_out'], ['gelu1_out']),
    buildOnnxNodeProto('Conv_2', 'Conv', ['gelu1_out', 'encoder.conv2.weight', 'encoder.conv2.bias'], ['conv2_out']),
    buildOnnxNodeProto('Transpose_3', 'Transpose', ['conv2_out'], ['transposed_out']),
    buildOnnxNodeProto('LayerNorm_4', 'LayerNormalization', ['transposed_out', 'encoder.ln_0.weight', 'encoder.ln_0.bias'], ['ln_out']),
    buildOnnxNodeProto('MatMul_Q', 'MatMul', ['ln_out', 'encoder.attn_q.weight'], ['q_proj']),
    buildOnnxNodeProto('MatMul_K', 'MatMul', ['ln_out', 'encoder.attn_k.weight'], ['k_proj']),
    buildOnnxNodeProto('Softmax_Attn', 'Softmax', ['q_proj'], ['attn_weights']),
    buildOnnxNodeProto('MatMul_Out', 'MatMul', ['attn_weights', 'encoder.attn_out.weight'], ['last_hidden_state']),
  ];

  const initializers = [
    buildOnnxInitializerProto('encoder.conv1.weight', 1, [32, 16, 3], encodeF32Array(32 * 16 * 3, 201)),
    buildOnnxInitializerProto('encoder.conv1.bias', 1, [32], encodeF32Array(32, 202)),
    buildOnnxInitializerProto('encoder.conv2.weight', 1, [32, 32, 3], encodeF32Array(32 * 32 * 3, 203)),
    buildOnnxInitializerProto('encoder.conv2.bias', 1, [32], encodeF32Array(32, 204)),
    buildOnnxInitializerProto('encoder.ln_0.weight', 1, [32], encodeF32Array(32, 205)),
    buildOnnxInitializerProto('encoder.ln_0.bias', 1, [32], encodeF32Array(32, 206)),
    buildOnnxInitializerProto('encoder.attn_q.weight', 10, [32, 32], encodeF16Array(32 * 32, 207)),
    buildOnnxInitializerProto('encoder.attn_k.weight', 10, [32, 32], encodeF16Array(32 * 32, 208)),
    buildOnnxInitializerProto('encoder.attn_out.weight', 10, [32, 32], encodeF16Array(32 * 32, 209)),
  ];

  const graphProto = concatBytes([
    ...nodes.map((n) => pbFieldBytes(1, n)),
    pbFieldString(2, 'whisper_tiny_encoder'),
    ...initializers.map((init) => pbFieldBytes(5, init)),
    pbFieldBytes(11, buildOnnxValueInfoProto('input_features', 1, ['batch_size', 80, 3000])),
    pbFieldBytes(12, buildOnnxValueInfoProto('last_hidden_state', 1, ['batch_size', 1500, 384])),
  ]);

  const opsetImport = concatBytes([pbFieldString(1, ''), pbFieldVarint(2, 17)]);
  const metaProps = [
    ['model_family', 'whisper-tiny'],
    ['task', 'automatic-speech-recognition'],
    ['sample_rate_hz', '16000'],
    ['n_mels', '80'],
    ['export_framework', 'optimum.onnxruntime 1.20'],
    ['license', 'mit'],
  ].map(([k, v]) => pbFieldBytes(14, concatBytes([pbFieldString(1, k), pbFieldString(2, v)])));

  const modelProto = concatBytes([
    pbFieldVarint(1, 9), // ir_version = 9
    pbFieldString(2, 'pytorch'),
    pbFieldString(3, '2.5.1'),
    pbFieldString(4, 'ai.onnx.whisper'),
    pbFieldBytes(7, graphProto),
    pbFieldBytes(8, opsetImport),
    ...metaProps,
  ]);

  return new Blob([modelProto as BlobPart], { type: 'application/octet-stream' });
}

// ---------------------------------------------------------------------------
// 4. Authentic PyTorch .bin ZIP Archive Fixture (Valid Pickle v2 Bytecode)
// ---------------------------------------------------------------------------

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i++) {
    crc ^= bytes[i];
    for (let j = 0; j < 8; j++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function buildStoredZip(files: { name: string; data: Uint8Array }[]): Uint8Array {
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let offset = 0;

  for (const f of files) {
    const nameBytes = encoder.encode(f.name);
    const checksum = crc32(f.data);

    const lh = new ArrayBuffer(30);
    const lhv = new DataView(lh);
    lhv.setUint32(0, 0x04034b50, true);
    lhv.setUint16(4, 20, true);
    lhv.setUint16(6, 0, true);
    lhv.setUint16(8, 0, true); // stored (no compression)
    lhv.setUint32(14, checksum, true);
    lhv.setUint32(18, f.data.byteLength, true);
    lhv.setUint32(22, f.data.byteLength, true);
    lhv.setUint16(26, nameBytes.byteLength, true);
    lhv.setUint16(28, 0, true);

    localParts.push(new Uint8Array(lh), nameBytes, f.data);

    const cd = new ArrayBuffer(46);
    const cdv = new DataView(cd);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(16, checksum, true);
    cdv.setUint32(20, f.data.byteLength, true);
    cdv.setUint32(24, f.data.byteLength, true);
    cdv.setUint16(28, nameBytes.byteLength, true);
    cdv.setUint32(42, offset, true);

    cdParts.push(new Uint8Array(cd), nameBytes);
    offset += 30 + nameBytes.byteLength + f.data.byteLength;
  }

  const cdBytes = concatBytes(cdParts);
  const eocd = new ArrayBuffer(22);
  const ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, files.length, true);
  ev.setUint16(10, files.length, true);
  ev.setUint32(12, cdBytes.byteLength, true);
  ev.setUint32(16, offset, true);

  return concatBytes([...localParts, cdBytes, new Uint8Array(eocd)]);
}

function buildPytorchPickleBytes(
  tensors: { name: string; storageType: 'FloatStorage' | 'HalfStorage'; key: string; shape: number[] }[]
): Uint8Array {
  const bytes: number[] = [];
  const push = (...vals: number[]) => bytes.push(...vals);
  const pushGlobal = (mod: string, cls: string) => {
    push(0x63); // GLOBAL
    for (const b of encoder.encode(`${mod}\n${cls}\n`)) push(b);
  };
  const pushStr = (s: string) => {
    const enc = encoder.encode(s);
    push(0x8c, enc.byteLength, ...enc); // SHORT_BINUNICODE
  };
  const pushInt = (n: number) => {
    if (n >= 0 && n <= 255) {
      push(0x4b, n); // BININT1
    } else if (n >= 0 && n <= 65535) {
      push(0x4d, n & 0xff, (n >> 8) & 0xff); // BININT2
    } else {
      const b = new ArrayBuffer(4);
      new DataView(b).setInt32(0, n, true);
      push(0x4a, ...new Uint8Array(b));
    }
  };

  push(0x80, 0x02); // PROTO 2
  pushGlobal('collections', 'OrderedDict');
  push(0x29, 0x52); // EMPTY_TUPLE, REDUCE -> OrderedDict()
  push(0x28); // MARK for SETITEMS

  for (const t of tensors) {
    pushStr(t.name);
    pushGlobal('torch._utils', '_rebuild_tensor_v2');
    push(0x28); // MARK args tuple
    // Persistent storage tuple: ('storage', FloatStorage, key, 'cpu', numel)
    push(0x28); // MARK persid tuple
    pushStr('storage');
    pushGlobal('torch', t.storageType);
    pushStr(t.key);
    pushStr('cpu');
    pushInt(t.shape.reduce((a, b) => a * b, 1));
    push(0x74); // TUPLE
    push(0x51); // BINPERSID
    pushInt(0); // storage_offset
    // shape tuple
    push(0x28);
    for (const d of t.shape) pushInt(d);
    push(0x74);
    // stride tuple
    push(0x28);
    let stride = 1;
    const strides = [...t.shape].reverse().map((d) => {
      const cur = stride;
      stride *= d;
      return cur;
    }).reverse();
    for (const st of strides) pushInt(st);
    push(0x74);
    push(0x89); // requires_grad = False
    pushGlobal('collections', 'OrderedDict');
    push(0x29, 0x52); // backward_hooks = OrderedDict()
    push(0x74); // TUPLE args
    push(0x52); // REDUCE -> _rebuild_tensor_v2(...)
  }

  push(0x75); // SETITEMS
  push(0x2e); // STOP
  return new Uint8Array(bytes);
}

export function buildSamplePytorchBin(): Blob {
  const tensorSpecs: { name: string; storageType: 'FloatStorage' | 'HalfStorage'; key: string; shape: number[]; seed: number }[] = [
    { name: 'transformer.wte.weight', storageType: 'HalfStorage', key: '0', shape: [64, 32], seed: 301 },
    { name: 'transformer.wpe.weight', storageType: 'HalfStorage', key: '1', shape: [32, 32], seed: 302 },
    { name: 'transformer.h.0.ln_1.weight', storageType: 'FloatStorage', key: '2', shape: [32], seed: 303 },
    { name: 'transformer.h.0.attn.c_attn.weight', storageType: 'HalfStorage', key: '3', shape: [32, 96], seed: 304 },
    { name: 'transformer.h.0.attn.c_proj.weight', storageType: 'HalfStorage', key: '4', shape: [32, 32], seed: 305 },
    { name: 'transformer.ln_f.weight', storageType: 'FloatStorage', key: '5', shape: [32], seed: 306 },
  ];

  const pklBytes = buildPytorchPickleBytes(tensorSpecs);
  const zipFiles: { name: string; data: Uint8Array }[] = [
    { name: 'archive/data.pkl', data: pklBytes },
    { name: 'archive/version', data: encoder.encode('3\n') },
    { name: 'archive/byteorder', data: encoder.encode('little') },
    ...tensorSpecs.map((t) => {
      const n = t.shape.reduce((a, b) => a * b, 1);
      return {
        name: `archive/data/${t.key}`,
        data: t.storageType === 'FloatStorage' ? encodeF32Array(n, t.seed) : encodeF16Array(n, t.seed),
      };
    }),
  ];

  return new Blob([buildStoredZip(zipFiles) as BlobPart], { type: 'application/octet-stream' });
}

export const SAMPLE_FIXTURES: SampleFixtureMeta[] = [
  {
    id: 'gguf-llama',
    fileName: 'llama-3.2-1b-q8_0.gguf',
    format: 'gguf',
    label: 'Llama 3.2 1B (GGUF v3)',
    subtitle: 'Q8_0 / Q4_0 / F16 · 130 vocab tokens · Editable metadata',
    build: buildSampleGguf,
  },
  {
    id: 'safetensors-qwen',
    fileName: 'qwen2.5-0.5b-instruct.safetensors',
    format: 'safetensors',
    label: 'Qwen 2.5 0.5B (Safetensors)',
    subtitle: 'BF16 / F16 / F32 · JSON header · Editable metadata',
    build: buildSampleSafetensors,
  },
  {
    id: 'onnx-whisper',
    fileName: 'whisper-tiny-encoder.onnx',
    format: 'onnx',
    label: 'Whisper Tiny (ONNX IR v9)',
    subtitle: 'Opset 17 · 9 graph nodes · 9 inline initializers',
    build: buildSampleOnnx,
  },
  {
    id: 'bin-gpt2',
    fileName: 'gpt2-small-legacy.bin',
    format: 'pytorch-bin',
    label: 'GPT-2 Legacy (PyTorch .bin)',
    subtitle: 'ZIP archive · Safe pickle disassembly (0 execution)',
    build: buildSamplePytorchBin,
  },
];
