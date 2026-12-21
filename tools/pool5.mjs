// The pinned graph ends in Reshape(1,25,15,1024) followed by ReduceMean(axis=2).
// Preserve every parameter and change only the group size and declared frame count.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync, readFileSync, writeFileSync} from 'node:fs';

const model = readFileSync('data/onnx/mert-l9.onnx');
assert.equal(createHash('sha256').update(model).digest('hex'),
             'afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba');
function unique(pattern) {
  const index = model.indexOf(pattern);
  assert(index >= 0 && index === model.lastIndexOf(pattern));
  return index;
}

const shape = unique(Buffer.from(new BigInt64Array([1n, 25n, 15n, 1024n]).buffer));
const output = unique(Buffer.from('0a0208010a0208190a03088008', 'hex'));
model.writeBigInt64LE(75n, shape + 8);
model.writeBigInt64LE(5n, shape + 16);
model[output + 7] = 75;
const path = 'data/onnx/mert-l9-pool5.onnx';
if (existsSync(path)) {
  assert(model.equals(readFileSync(path)), 'The existing Pooling 5 graph differs from the pinned export.');
} else {
  writeFileSync(path, model, {flag: 'wx'});
}
