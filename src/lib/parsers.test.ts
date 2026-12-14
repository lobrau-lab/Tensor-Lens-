import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSampleGguf,
  buildSampleOnnx,
  buildSamplePytorchBin,
  buildSampleSafetensors,
} from './sampleModels';
import {
  buildTextDump,
  cloneModelWithEdits,
  parseModelFile,
  sampleTensorWeights,
} from './parsers';

test('safetensors: header-only parse, weight sampling, and non-destructive binary clone round-trip', async () => {
  const blob = buildSampleSafetensors();
  const parsed = await parseModelFile(blob, 'qwen2.5-0.5b-instruct.safetensors');

  assert.equal(parsed.format, 'safetensors');
  assert.equal(parsed.tensors.length, 12);
  assert.ok(parsed.totalParams > 0);
  assert.equal(parsed.editableMetadata, true);
  assert.equal(
    parsed.metadata.find((m) => m.key === 'architecture')?.value,
    'Qwen2ForCausalLM'
  );

  // Sample first 20 raw numeric values from a BF16 tensor and an F32 tensor
  const bf16Sample = await sampleTensorWeights(blob, parsed, 'model.embed_tokens.weight', 20);
  assert.equal(bf16Sample.values.length, 20);
  assert.ok(bf16Sample.rawHex.length > 0);

  const f32Sample = await sampleTensorWeights(blob, parsed, 'model.norm.weight', 20);
  assert.equal(f32Sample.values.length, 20);

  // Non-destructively edit metadata & clone binary
  const clone = cloneModelWithEdits(blob, parsed, [
    { key: 'license', value: 'mit-audited' },
    { key: 'custom.inspector_note', value: 'Verified zero-copy header rewrite' },
  ]);

  assert.equal(clone.plan.newDataStart % 8, 0);
  assert.equal(clone.plan.payloadBytes, parsed.fileSize - parsed.dataStart);

  // Re-parse cloned binary and confirm weights are byte-for-byte identical
  const reparsed = await parseModelFile(clone.blob, clone.suggestedFileName);
  assert.equal(reparsed.metadata.find((m) => m.key === 'license')?.value, 'mit-audited');
  assert.equal(
    reparsed.metadata.find((m) => m.key === 'custom.inspector_note')?.value,
    'Verified zero-copy header rewrite'
  );
  const clonedF32Sample = await sampleTensorWeights(clone.blob, reparsed, 'model.norm.weight', 20);
  assert.deepEqual(clonedF32Sample.values, f32Sample.values);
  assert.equal(clonedF32Sample.rawHex, f32Sample.rawHex);
});

test('gguf v3: sequential header parse, tokenizer vocab, Q8_0/Q4_0 sampling, and non-destructive clone round-trip', async () => {
  const blob = buildSampleGguf();
  const parsed = await parseModelFile(blob, 'llama-3.2-1b-q8_0.gguf');

  assert.equal(parsed.format, 'gguf');
  assert.equal(parsed.version, 'v3');
  assert.equal(parsed.alignment, 32);
  assert.equal(parsed.tensors.length, 12);
  assert.ok((parsed.tokenizerTokens?.length ?? 0) >= 100);
  assert.equal(parsed.tokenizerTokens?.[0], '<|begin_of_text|>');

  // Sample Q8_0 and Q4_0 quantized tensors
  const q8Sample = await sampleTensorWeights(blob, parsed, 'token_embd.weight', 20);
  assert.equal(q8Sample.dtype, 'Q8_0');
  assert.equal(q8Sample.values.length, 20);

  const q4Sample = await sampleTensorWeights(blob, parsed, 'blk.0.attn_k.weight', 20);
  assert.equal(q4Sample.dtype, 'Q4_0');
  assert.equal(q4Sample.values.length, 20);

  // Non-destructive GGUF edit & clone
  const clone = cloneModelWithEdits(blob, parsed, [
    { key: 'general.name', value: 'Llama-3.2-1B-Custom-Audited' },
    { key: 'llama.context_length', value: '65536' },
    { key: 'custom.audit_tag', value: 'clean-v3-clone' },
  ]);

  assert.equal(clone.plan.newDataStart % 32, 0);
  assert.equal(clone.plan.payloadBytes, parsed.fileSize - parsed.dataStart);

  // Re-parse cloned GGUF binary and verify values & intact Q8_0 / Q4_0 tensors
  const reparsed = await parseModelFile(clone.blob, clone.suggestedFileName);
  assert.equal(reparsed.metadata.find((m) => m.key === 'general.name')?.value, 'Llama-3.2-1B-Custom-Audited');
  assert.equal(reparsed.metadata.find((m) => m.key === 'llama.context_length')?.value, 65536);
  assert.equal(reparsed.metadata.find((m) => m.key === 'custom.audit_tag')?.value, 'clean-v3-clone');
  assert.equal(reparsed.tokenizerTokens?.length, parsed.tokenizerTokens?.length);

  const clonedQ8Sample = await sampleTensorWeights(clone.blob, reparsed, 'token_embd.weight', 20);
  assert.deepEqual(clonedQ8Sample.values, q8Sample.values);
  assert.equal(clonedQ8Sample.rawHex, q8Sample.rawHex);
});

test('onnx: protobuf wire-format graph inspection, metadata_props, and initializer weight sampling', async () => {
  const blob = buildSampleOnnx();
  const parsed = await parseModelFile(blob, 'whisper-tiny-encoder.onnx');

  assert.equal(parsed.format, 'onnx');
  assert.equal(parsed.version, 'IR v9');
  assert.equal(parsed.onnxGraph?.nodes.length, 9);
  assert.equal(parsed.onnxGraph?.inputs[0].name, 'input_features');
  assert.equal(parsed.onnxGraph?.outputs[0].name, 'last_hidden_state');
  assert.equal(parsed.tensors.length, 9);

  const sample = await sampleTensorWeights(blob, parsed, 'encoder.conv1.weight', 20);
  assert.equal(sample.dtype, 'F32');
  assert.equal(sample.values.length, 20);
});

test('pytorch .bin: safe ZIP + pickle bytecode disassembly without execution & tensor slice sampling', async () => {
  const blob = buildSamplePytorchBin();
  const parsed = await parseModelFile(blob, 'gpt2-small-legacy.bin');

  assert.equal(parsed.format, 'pytorch-bin');
  assert.equal(parsed.tensors.length, 6);
  assert.equal(parsed.pickleAudit?.suspiciousGlobals.length, 0);
  assert.ok((parsed.pickleAudit?.disassembly.length ?? 0) > 20);

  const sample = await sampleTensorWeights(blob, parsed, 'transformer.wte.weight', 20);
  assert.equal(sample.dtype, 'F16');
  assert.equal(sample.values.length, 20);

  const dumpTxt = buildTextDump(parsed, false);
  assert.ok(dumpTxt.includes('SAFE PICKLE BYTECODE DISASSEMBLY'));
  assert.ok(dumpTxt.includes('transformer.wte.weight'));
});

test('corrupted files produce clear validation errors', async () => {
  const badSafe = new Blob([new Uint8Array([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f])]);
  await assert.rejects(() => parseModelFile(badSafe, 'corrupt.safetensors'), /Corrupted \.safetensors/);

  const badGguf = new Blob([new TextEncoder().encode('NOT_GGUF_HEADER_BYTES_123456')]);
  await assert.rejects(() => parseModelFile(badGguf, 'broken.gguf'), /Invalid GGUF magic/);
});
