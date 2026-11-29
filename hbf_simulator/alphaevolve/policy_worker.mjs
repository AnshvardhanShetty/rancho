// Run the candidate with memory and scalar inputs only.
import fs from "node:fs";

const module = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const imports = {};
for (const entry of WebAssembly.Module.imports(module)) {
  // The C++ library can report an abort. The candidate gets no system calls.
  if (entry.kind !== "function" || entry.module !== "wasi_snapshot_preview1"
      || !["proc_exit", "fd_write", "fd_close", "fd_seek", "clock_time_get"].includes(entry.name)) {
    throw new Error("Unexpected WebAssembly import");
  }
  imports[entry.name] = () => { throw new Error("Candidate attempted a system call"); };
}
const { exports } = new WebAssembly.Instance(module, { wasi_snapshot_preview1: imports });
exports._initialize?.();
const offerOffset = exports.offer_buffer();
const answerOffset = exports.answer_buffer();

const offer = Buffer.alloc(96);
function readOffer() {
  let offset = 0;
  while (offset < offer.length) {
    const received = fs.readSync(0, offer, offset, offer.length - offset, null);
    if (received === 0) {
      if (offset !== 0) throw new Error("Incomplete offer");
      return false;
    }
    offset += received;
  }
  return true;
}

while (readOffer()) {
  new Uint8Array(exports.memory.buffer, offerOffset, offer.length).set(offer);
  exports.decide();
  const answer = Buffer.from(exports.memory.buffer, answerOffset, 40);
  let offset = 0;
  while (offset < answer.length)
    offset += fs.writeSync(1, answer, offset, answer.length - offset);
}
