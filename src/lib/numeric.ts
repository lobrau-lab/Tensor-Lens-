export const SAFETENSORS_DTYPE_BYTES: Record<string, number> = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  F8_E5M2: 1,
  F8_E4M3: 1,
  I16: 2,
  U16: 2,
  F16: 2,
  BF16: 2,
  I32: 4,
  U32: 4,
  F32: 4,
  I64: 8,
  U64: 8,
  F64: 8,
};

export const GGML_QUANT_TYPES: Record<number, { name: string; blockSize: number; bytesPerBlock: number }> = {
  0: { name: 'F32', blockSize: 1, bytesPerBlock: 4 },
  1: { name: 'F16', blockSize: 1, bytesPerBlock: 2 },
  2: { name: 'Q4_0', blockSize: 32, bytesPerBlock: 18 },
  3: { name: 'Q4_1', blockSize: 32, bytesPerBlock: 20 },
  6: { name: 'Q5_0', blockSize: 32, bytesPerBlock: 22 },
  7: { name: 'Q5_1', blockSize: 32, bytesPerBlock: 24 },
  8: { name: 'Q8_0', blockSize: 32, bytesPerBlock: 34 },
  9: { name: 'Q8_1', blockSize: 32, bytesPerBlock: 36 },
  10: { name: 'Q2_K', blockSize: 256, bytesPerBlock: 84 },
  11: { name: 'Q3_K', blockSize: 256, bytesPerBlock: 110 },
  12: { name: 'Q4_K', blockSize: 256, bytesPerBlock: 144 },
  13: { name: 'Q5_K', blockSize: 256, bytesPerBlock: 176 },
  14: { name: 'Q6_K', blockSize: 256, bytesPerBlock: 210 },
  15: { name: 'Q8_K', blockSize: 256, bytesPerBlock: 292 },
  24: { name: 'I8', blockSize: 1, bytesPerBlock: 1 },
  25: { name: 'I16', blockSize: 1, bytesPerBlock: 2 },
  26: { name: 'I32', blockSize: 1, bytesPerBlock: 4 },
  27: { name: 'I64', blockSize: 1, bytesPerBlock: 8 },
  28: { name: 'F64', blockSize: 1, bytesPerBlock: 8 },
  30: { name: 'BF16', blockSize: 1, bytesPerBlock: 2 },
};

const scratchBuf = new ArrayBuffer(4);
const scratchView = new DataView(scratchBuf);

export function float16ToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

export function float32ToFloat16(val: number): number {
  scratchView.setFloat32(0, val, true);
  const f = scratchView.getUint32(0, true);
  const sign = (f >> 16) & 0x8000;
  let exp = ((f >> 23) & 0xff) - 127 + 15;
  const frac = f & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    const mant = (frac | 0x00800000) >> (1 - exp + 13);
    return sign | mant;
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | (frac >> 13);
}

export function bfloat16ToFloat32(bits: number): number {
  scratchView.setUint32(0, (bits & 0xffff) << 16, true);
  return scratchView.getFloat32(0, true);
}

export function float32ToBfloat16(val: number): number {
  scratchView.setFloat32(0, val, true);
  const u = scratchView.getUint32(0, true);
  return (u >>> 16) & 0xffff;
}

export function bytesToHex(bytes: Uint8Array, maxBytes = 32): string {
  const limit = Math.min(bytes.length, maxBytes);
  const parts: string[] = [];
  for (let i = 0; i < limit; i++) {
    parts.push(bytes[i].toString(16).padStart(2, '0'));
  }
  return parts.join(' ');
}

export function decodeNumericSlice(raw: Uint8Array, dtype: string, count = 20): number[] {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const upper = dtype.toUpperCase();
  const values: number[] = [];

  if (upper === 'F32') {
    const n = Math.min(count, Math.floor(raw.byteLength / 4));
    for (let i = 0; i < n; i++) values.push(view.getFloat32(i * 4, true));
  } else if (upper === 'F64') {
    const n = Math.min(count, Math.floor(raw.byteLength / 8));
    for (let i = 0; i < n; i++) values.push(view.getFloat64(i * 8, true));
  } else if (upper === 'F16') {
    const n = Math.min(count, Math.floor(raw.byteLength / 2));
    for (let i = 0; i < n; i++) values.push(float16ToFloat32(view.getUint16(i * 2, true)));
  } else if (upper === 'BF16') {
    const n = Math.min(count, Math.floor(raw.byteLength / 2));
    for (let i = 0; i < n; i++) values.push(bfloat16ToFloat32(view.getUint16(i * 2, true)));
  } else if (upper === 'I8') {
    const n = Math.min(count, raw.byteLength);
    for (let i = 0; i < n; i++) values.push(view.getInt8(i));
  } else if (upper === 'U8' || upper === 'BOOL') {
    const n = Math.min(count, raw.byteLength);
    for (let i = 0; i < n; i++) values.push(view.getUint8(i));
  } else if (upper === 'I16') {
    const n = Math.min(count, Math.floor(raw.byteLength / 2));
    for (let i = 0; i < n; i++) values.push(view.getInt16(i * 2, true));
  } else if (upper === 'U16') {
    const n = Math.min(count, Math.floor(raw.byteLength / 2));
    for (let i = 0; i < n; i++) values.push(view.getUint16(i * 2, true));
  } else if (upper === 'I32') {
    const n = Math.min(count, Math.floor(raw.byteLength / 4));
    for (let i = 0; i < n; i++) values.push(view.getInt32(i * 4, true));
  } else if (upper === 'U32') {
    const n = Math.min(count, Math.floor(raw.byteLength / 4));
    for (let i = 0; i < n; i++) values.push(view.getUint32(i * 4, true));
  } else if (upper === 'I64') {
    const n = Math.min(count, Math.floor(raw.byteLength / 8));
    for (let i = 0; i < n; i++) values.push(Number(view.getBigInt64(i * 8, true)));
  } else if (upper === 'Q8_0') {
    let offset = 0;
    while (values.length < count && offset + 34 <= raw.byteLength) {
      const scale = float16ToFloat32(view.getUint16(offset, true));
      for (let q = 0; q < 32 && values.length < count; q++) {
        values.push(view.getInt8(offset + 2 + q) * scale);
      }
      offset += 34;
    }
  } else if (upper === 'Q4_0') {
    let offset = 0;
    while (values.length < count && offset + 18 <= raw.byteLength) {
      const scale = float16ToFloat32(view.getUint16(offset, true));
      const lows: number[] = [];
      const highs: number[] = [];
      for (let i = 0; i < 16; i++) {
        const b = raw[offset + 2 + i];
        lows.push(((b & 0x0f) - 8) * scale);
        highs.push((((b >> 4) & 0x0f) - 8) * scale);
      }
      for (const v of [...lows, ...highs]) {
        if (values.length >= count) break;
        values.push(v);
      }
      offset += 18;
    }
  } else if (upper === 'Q4_1') {
    let offset = 0;
    while (values.length < count && offset + 20 <= raw.byteLength) {
      const scale = float16ToFloat32(view.getUint16(offset, true));
      const minVal = float16ToFloat32(view.getUint16(offset + 2, true));
      const lows: number[] = [];
      const highs: number[] = [];
      for (let i = 0; i < 16; i++) {
        const b = raw[offset + 4 + i];
        lows.push((b & 0x0f) * scale + minVal);
        highs.push(((b >> 4) & 0x0f) * scale + minVal);
      }
      for (const v of [...lows, ...highs]) {
        if (values.length >= count) break;
        values.push(v);
      }
      offset += 20;
    }
  } else {
    throw new Error(`Unsupported dtype '${dtype}' for direct numeric decoding.`);
  }

  return values;
}

export function computeSampleStats(values: number[]): { min: number; max: number; mean: number; std: number } {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) {
    return { min: 0, max: 0, mean: 0, std: 0 };
  }
  let min = finite[0];
  let max = finite[0];
  let sum = 0;
  for (const v of finite) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  const mean = sum / finite.length;
  let sq = 0;
  for (const v of finite) {
    sq += (v - mean) ** 2;
  }
  return { min, max, mean, std: Math.sqrt(sq / finite.length) };
}

export function formatParamCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(2)}K`;
  return n.toLocaleString('en-US');
}

export function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KiB', 'MiB', 'GiB', 'TiB'];
  let val = bytes / 1024;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(2)} ${units[idx]}`;
}

export function formatHexOffset(offset: number): string {
  return `0x${offset.toString(16).padStart(8, '0')}`;
}
