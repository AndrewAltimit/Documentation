// Encodes one field exactly as protobuf does: tag = (field << 3) | wire type as a varint,
// then a varint, ZigZag varint, fixed-width or length-delimited payload. BigInt throughout,
// so negative int32/int64 sign-extend to 64 bits and take ten bytes, as in the real format.
const U64 = (1n << 64n) - 1n;
export function varint(n) {
  const out = [];
  let v = n & U64;
  do { const b = Number(v & 0x7fn); v >>= 7n; out.push(v ? b | 0x80 : b); } while (v);
  return out;
}
export const zigzag = (n) => (n >= 0n ? n * 2n : -n * 2n - 1n);
const RANGE = { int32: [-(1n << 31n), (1n << 31n) - 1n], sint32: [-(1n << 31n), (1n << 31n) - 1n], uint32: [0n, (1n << 32n) - 1n], fixed32: [0n, (1n << 32n) - 1n], int64: [-(1n << 63n), (1n << 63n) - 1n] };

export function encode(type, field, text) {
  const tag = (wire) => varint((BigInt(field) << 3n) | BigInt(wire));
  if (type === 'string') { const b = [...new TextEncoder().encode(text)]; return { wire: 2, tag: tag(2), len: varint(BigInt(b.length)), value: b, note: `${b.length} UTF-8 byte${b.length === 1 ? '' : 's'}` }; }
  if (type === 'double') {
    const x = Number(text);
    if (text.trim() === '' || Number.isNaN(x)) return { error: 'not a number' };
    const d = new DataView(new ArrayBuffer(8)); d.setFloat64(0, x, true);
    return { wire: 1, tag: tag(1), len: [], value: Array.from({ length: 8 }, (_, i) => d.getUint8(i)), note: 'IEEE 754 double, little-endian' };
  }
  if (!/^\s*-?\d+\s*$/.test(text)) return { error: 'not an integer' };
  const n = BigInt(text.trim()), [lo, hi] = RANGE[type];
  if (n < lo || n > hi) return { error: `out of range for ${type}` };
  if (type === 'fixed32') return { wire: 5, tag: tag(5), len: [], value: [0n, 8n, 16n, 24n].map((s) => Number((n >> s) & 0xffn)), note: 'always 4 bytes, little-endian' };
  if (type === 'sint32') return { wire: 0, tag: tag(0), len: [], value: varint(zigzag(n)), note: `ZigZag maps ${n} to ${zigzag(n)}` };
  return { wire: 0, tag: tag(0), len: [], value: varint(n), note: n < 0n ? 'sign-extended to 64 bits, so ten bytes' : 'base-128 varint, low group first' };
}
/** proto3 implicit presence: the type's zero value is not written. */
export const isDefault = (type, text) => (type === 'string' ? text === '' : Number(text) === 0 && !Object.is(Number(text), -0));

export default function (lab) {
  const s = lab.canvas({ height: 300, label: 'The bytes of one encoded protobuf field, in hexadecimal and binary' });
  const EXAMPLE = { int32: '300', sint32: '-1', uint32: '300', int64: '-1', fixed32: '300', double: '0.1', string: 'ann' };
  const type = lab.select({ label: 'Type', value: 'int32', options: ['int32', 'sint32', 'uint32', 'int64', 'fixed32', 'double', 'string'], onChange(t) { input.value = EXAMPLE[t]; } });
  const box = document.createElement('label'), cap = document.createElement('span'), input = document.createElement('input');
  box.className = 'lab__ctl'; cap.textContent = 'Value';
  Object.assign(input, { type: 'text', value: '300', maxLength: 20, spellcheck: false, autocomplete: 'off' });
  box.append(cap, input); lab.controls.append(box);
  input.addEventListener('input', () => lab.redraw());
  const field = lab.slider({ label: 'Field number', min: 1, max: 20, step: 1, value: 3 });
  lab.button('Try -1', () => { input.value = '-1'; if (['uint32', 'fixed32', 'string'].includes(type.value)) type.value = 'int32'; });
  lab.legend([['c1', 'Tag'], ['c4', 'Length'], ['c3', 'Value'], ['c2', 'Continuation bit']]);
  const size = lab.readout('On the wire'), json = lab.readout('As JSON');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), text = input.value, e = encode(type.value, field.value, text);
    const mono = '"IBM Plex Mono", ui-monospace, Consolas, monospace';
    if (e.error) { s.text(`"${text}" is ${e.error}`, 4, 40, { size: 15, color: c.c2 }); size('none'); json('none'); return; }
    const tagN = field.value * 8 + e.wire;
    s.text(`tag = (${field.value} << 3) | ${e.wire} = ${tagN}`, 2, 18, { size: 15, weight: 600 });
    s.text(['wire type 0, VARINT', 'wire type 1, I64', 'wire type 2, LEN', '', '', 'wire type 5, I32'][e.wire] + `; ${e.note}`, 2, 38, { size: 13, color: c.ink2 });
    const bytes = [...e.tag.map((b) => [b, 'c1', true]), ...e.len.map((b) => [b, 'c4', true]), ...e.value.map((b) => [b, 'c3', e.wire === 0])];
    const bw = 74, gap = 6, per = Math.max(1, Math.floor((s.w + gap) / (bw + gap))), rows = Math.min(Math.ceil(bytes.length / per), 4), hh = Math.min(68, (s.h - 84) / rows - 8);
    bytes.slice(0, per * 4).forEach(([b, col, isVar], i) => {
      const x = (i % per) * (bw + gap) + 1, y = 54 + Math.floor(i / per) * (hh + 8);
      ctx.fillStyle = ctx.strokeStyle = c[col]; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.15; ctx.fillRect(x, y, bw, hh); ctx.globalAlpha = 1; ctx.strokeRect(x, y, bw, hh);
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.font = `600 17px ${mono}`; ctx.fillStyle = c.ink; ctx.fillText(b.toString(16).padStart(2, '0'), x + bw / 2, y + hh * 0.3);
      const bits = b.toString(2).padStart(8, '0'); ctx.font = `12px ${mono}`;
      [...bits].forEach((bit, k) => { ctx.fillStyle = k === 0 && isVar ? c.c2 : c.ink2; ctx.fillText(bit, x + bw / 2 + (k - 3.5) * 8, y + hh * 0.7); });
    });
    const y = 54 + rows * (hh + 8) + 14;
    if (e.wire === 0 && e.value.length <= 5 && y < s.h - 52) {
      const groups = e.value.map((b) => (b & 0x7f).toString(2).padStart(7, '0')).reverse();
      s.text('Drop the continuation bits and reverse the groups:', 2, y, { size: 13, color: c.ink2 });
      ctx.font = `13px ${mono}`; ctx.fillStyle = c.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      ctx.fillText(`${groups.join(' ')} = ${groups.reduce((a, b) => a * 128n + BigInt(`0b${b}`), 0n)}`, 2, y + 22);
    }
    if (isDefault(type.value, text)) s.text('Without explicit presence, zero is not sent.', 2, s.h - 28, { size: 13, color: c.c2 });
    const alt = ['int32', 'sint32', 'fixed32', 'string'].map((t) => [t, encode(t, field.value, text.trim())]).filter(([, r]) => !r.error);
    if (type.value !== 'string' && alt.length > 1) s.text(`Bytes for ${text.trim()} as:  ${alt.map(([t, r]) => `${t} ${r.len.length + r.value.length}`).join('   ')}`, 2, s.h - 6, { size: 13, weight: 600 });
    size(`${bytes.length} bytes`);
    json(`${new TextEncoder().encode(`{"value":${type.value === 'string' ? JSON.stringify(text) : type.value === 'int64' ? `"${text.trim()}"` : text.trim()}}`).length} bytes`);
  });
}
