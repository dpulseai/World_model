import { describe, it, expect } from 'vitest';
import { flipPixelsY } from '../utils/bufferExporter';

describe('bufferExporter - flipPixelsY', () => {
  it('correctly flips a 2x2 RGBA image buffer upside-down', () => {
    // 2x2 image = 4 pixels, 16 bytes total
    // Row 0 (bottom row in WebGL):
    //   Pixel (0,0): Red (255, 0, 0, 255)
    //   Pixel (1,0): Green (0, 255, 0, 255)
    // Row 1 (top row in WebGL):
    //   Pixel (0,1): Blue (0, 0, 255, 255)
    //   Pixel (1,1): Yellow (255, 255, 0, 255)
    const input = new Uint8Array([
      // Row 0 (bottom)
      255, 0, 0, 255,    0, 255, 0, 255,
      // Row 1 (top)
      0, 0, 255, 255,    255, 255, 0, 255,
    ]);

    const flipped = flipPixelsY(input, 2, 2);

    // After flip, Row 0 in output should be Row 1 of input: Blue, Yellow
    // Row 1 in output should be Row 0 of input: Red, Green
    const expected = new Uint8ClampedArray([
      // New Row 0 (from input top)
      0, 0, 255, 255,    255, 255, 0, 255,
      // New Row 1 (from input bottom)
      255, 0, 0, 255,    0, 255, 0, 255,
    ]);

    expect(flipped).toEqual(expected);
  });

  it('correctly flips a 3x3 single-channel or multi-pixel buffer', () => {
    const width = 3;
    const height = 3;
    const input = new Uint8Array(width * height * 4);

    // Fill each row with distinct marker byte
    // Row 0 -> 10, Row 1 -> 20, Row 2 -> 30
    for (let x = 0; x < width * 4; x++) {
      input[0 * width * 4 + x] = 10;
      input[1 * width * 4 + x] = 20;
      input[2 * width * 4 + x] = 30;
    }

    const flipped = flipPixelsY(input, width, height);

    // Flipped row 0 should be 30
    for (let x = 0; x < width * 4; x++) {
      expect(flipped[0 * width * 4 + x]).toBe(30);
    }
    // Flipped row 1 should be 20
    for (let x = 0; x < width * 4; x++) {
      expect(flipped[1 * width * 4 + x]).toBe(20);
    }
    // Flipped row 2 should be 10
    for (let x = 0; x < width * 4; x++) {
      expect(flipped[2 * width * 4 + x]).toBe(10);
    }
  });

  it('is an identity involution when flipped twice', () => {
    const width = 4;
    const height = 4;
    const input = new Uint8Array(width * height * 4);
    for (let i = 0; i < input.length; i++) {
      input[i] = (i * 17) % 256;
    }

    const once = flipPixelsY(input, width, height);
    const twice = flipPixelsY(once, width, height);

    expect(new Uint8Array(twice.buffer)).toEqual(input);
  });
});
