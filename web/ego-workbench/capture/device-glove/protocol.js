'use strict';

const MatrixFrame = (() => {
  const frameLength = 593;
  const fingerNames = ['拇指', '食指', '中指', '无名指', '小指'];
  const regionNames = [...fingerNames, '掌心'];
  const colors = ['#e9b66d', '#5ed7ee', '#65e2ab', '#bba8f9', '#f7a4c5'];

  function crc16(bytes, length) {
    let crc = 0xffff;
    for (let i = 0; i < length; i++) {
      crc ^= bytes[i];
      for (let bit = 0; bit < 8; bit++) {
        crc = (crc >>> 1) ^ (crc & 1 ? 0xa001 : 0);
      }
    }
    return crc;
  }

  function decode(raw) {
    if (!raw || raw.length !== frameLength) return null;
    const bytes = Uint8Array.from(raw);
    const view = new DataView(bytes.buffer);
    const end = frameLength - 2;
    if (view.getUint16(0, true) !== 0x5aa5 || bytes[2] !== 1
      || view.getUint16(3, true) !== 0xfefd
      || view.getUint16(5, true) !== end
      || view.getUint16(30, true) !== 460
      || crc16(bytes, end) !== view.getUint16(end, true)) return null;

    const side = ['right', 'left'][bytes[503]] || null;
    const validMask = bytes[502] & 31;
    const fingertips = fingerNames.map((name, index) => {
      if (!(validMask & (1 << index))) return null;
      const offset = 504 + index * 14;
      const position = [0, 2, 4].map(i => view.getInt16(offset + i, true) / 100);
      const q = [6, 8, 10, 12].map(i => view.getInt16(offset + i, true));
      const norm = Math.hypot(...q);
      if (norm < 0.95 * 32767 || norm > 1.05 * 32767) return null;
      return {position, quaternion: q.map(value => value / norm)};
    });
    // The trailer has two candidate IMU triples. Their units and mapping
    // to the EMF coordinates have not been supplied by the vendor.
    const imuRaw = [575, 577, 579, 581, 583, 585].map(offset => view.getInt16(offset, true));
    const imu = {
      flags: bytes[574],
      gyro: imuRaw.slice(0, 3),
      accel: imuRaw.slice(3),
      timestamp: view.getUint32(587, true)
    };
    return {side, pressure: bytes.slice(32, 492), fingertips, imu};
  }

  // The supplied diagram numbers rows bottom-up, with 20 wire channels per row.
  function layout(side) {
    const left = side === 'left';
    const points = [];
    for (let row = 0; row < 23; row++) {
      for (let col = 0; col < 20; col++) {
        const finger = row >= 17;
        if (!finger && (row >= 15 || (left ? col < 4 : col >= 16))) continue;
        const bank = Math.floor(col / 4);
        const region = finger ? (left ? bank : 4 - bank) : 5;
        points.push({channel: row * 20 + col, region, row, col});
      }
    }
    return points;
  }

  // Older files saved a dense array: fingers in anatomical order, followed by
  // the palm in screen order (top left to bottom right).
  function remapDense(dense, points) {
    if (!Array.isArray(dense) || dense.length !== 360) return null;
    const pressure = new Array(460).fill(0);
    const order = [...points].sort((a, b) =>
      a.region - b.region || b.row - a.row || a.col - b.col);
    order.forEach(({channel}, index) => { pressure[channel] = dense[index]; });
    return pressure;
  }

  return {decode, layout, remapDense, fingerNames, regionNames, colors};
})();
