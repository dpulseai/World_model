import * as THREE from 'three';

/**
 * Inverts the Y-axis of a raw WebGL pixel buffer (converts bottom-up to top-down).
 *
 * @param pixels - Raw RGBA pixel array (length = width * height * 4)
 * @param width - Image width in pixels
 * @param height - Image height in pixels
 * @returns Flipped Uint8ClampedArray suitable for ImageData / Canvas rendering
 */
export function flipPixelsY(
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number
): Uint8ClampedArray {
  const rowBytes = width * 4;
  const flipped = new Uint8ClampedArray(pixels.length);

  for (let y = 0; y < height; y++) {
    const srcRow = height - 1 - y;
    const srcOffset = srcRow * rowBytes;
    const dstOffset = y * rowBytes;
    flipped.set(pixels.subarray(srcOffset, srcOffset + rowBytes), dstOffset);
  }

  return flipped;
}

/**
 * Encodes flipped RGBA pixels into a PNG Blob using an in-memory HTMLCanvasElement.
 */
export async function rgbaToPngBlob(
  flippedPixels: Uint8ClampedArray,
  width: number,
  height: number
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context for pixel encoding');
  }

  const imgData = ctx.createImageData(width, height);
  imgData.data.set(flippedPixels);
  ctx.putImageData(imgData, 0, 0);

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error('Failed to encode canvas buffer to PNG Blob'));
      }
    }, 'image/png');
  });
}

/**
 * Imperatively renders offscreen Depth and Surface Normal maps from the current camera view.
 *
 * Used by Stage 4 (Photorealistic Render Bridge) to condition ControlNet-Union / FLUX.1-dev.
 */
export async function captureCameraBuffers(
  gl: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  width: number = 1024,
  height: number = 1024
): Promise<{ depthBlob: Blob; normalBlob: Blob }> {
  // Create offscreen WebGL render target
  const renderTarget = new THREE.WebGLRenderTarget(width, height, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
  });

  // Step 1: Temporarily hide all non-structural helper objects (grid, transform controls, etc.)
  const hiddenHelpers: THREE.Object3D[] = [];
  scene.traverse((obj) => {
    if (obj.userData?.isHelper && obj.visible) {
      obj.visible = false;
      hiddenHelpers.push(obj);
    }
  });

  const previousOverride = scene.overrideMaterial;
  const previousBackground = scene.background;
  scene.background = null; // Clean alpha / neutral background

  const rawPixels = new Uint8Array(width * height * 4);
  let depthBlob: Blob;
  let normalBlob: Blob;

  try {
    // Step 2: Depth Pass
    const depthMaterial = new THREE.MeshDepthMaterial({
      depthPacking: THREE.BasicDepthPacking,
    });
    scene.overrideMaterial = depthMaterial;
    gl.setRenderTarget(renderTarget);
    gl.clear();
    gl.render(scene, camera);
    gl.readRenderTargetPixels(renderTarget, 0, 0, width, height, rawPixels);

    const flippedDepth = flipPixelsY(rawPixels, width, height);
    depthBlob = await rgbaToPngBlob(flippedDepth, width, height);
    depthMaterial.dispose();

    // Step 3: Normal Pass
    const normalMaterial = new THREE.MeshNormalMaterial();
    scene.overrideMaterial = normalMaterial;
    gl.setRenderTarget(renderTarget);
    gl.clear();
    gl.render(scene, camera);
    gl.readRenderTargetPixels(renderTarget, 0, 0, width, height, rawPixels);

    const flippedNormal = flipPixelsY(rawPixels, width, height);
    normalBlob = await rgbaToPngBlob(flippedNormal, width, height);
    normalMaterial.dispose();
  } finally {
    // Step 4: Cleanup & restore scene state
    gl.setRenderTarget(null);
    scene.overrideMaterial = previousOverride;
    scene.background = previousBackground;
    renderTarget.dispose();

    // Restore helper visibility
    for (const helper of hiddenHelpers) {
      helper.visible = true;
    }
  }

  return { depthBlob, normalBlob };
}
