"""
Non-Planar Geometry Acquisition via Gray Code Structured Light.

Projects a sequence of binary stripe patterns (Gray code) both horizontally
and vertically. Each camera pixel that sees the projection can be decoded
to determine exactly which projector pixel illuminated it, giving a dense
per-pixel correspondence map that works for arbitrary surface geometry.

Also includes photometric calibration for full scene simulation.
"""

import cv2
import numpy as np
import time
import matplotlib.pyplot as plt


def _to_gray_code(n):
    """Convert integer to Gray code."""
    return n ^ (n >> 1)


def _generate_gray_code_patterns(width, height, axis='x'):
    """
    Generate Gray code stripe patterns for one axis at exact content dimensions.
    
    Args:
        width: content area width
        height: content area height
        axis: 'x' for vertical stripes (encode columns), 'y' for horizontal stripes (encode rows)
    
    Returns:
        patterns: list of 2D numpy arrays (height x width), each is a binary pattern (0 or 255)
        n_bits: number of bits used
    """
    resolution = width if axis == 'x' else height
    n_bits = int(np.ceil(np.log2(max(resolution, 2))))
    
    patterns = []
    for bit in range(n_bits):
        if axis == 'x':
            # Vertical stripes: each column value based on its Gray code bit
            row = np.zeros(width, dtype=np.uint8)
            for col in range(width):
                gray = _to_gray_code(col)
                row[col] = 255 if (gray >> (n_bits - 1 - bit)) & 1 else 0
            pattern = np.tile(row, (height, 1))  # height x width
        else:
            # Horizontal stripes: each row value based on its Gray code bit
            col_vals = np.zeros(height, dtype=np.uint8)
            for r in range(height):
                gray = _to_gray_code(r)
                col_vals[r] = 255 if (gray >> (n_bits - 1 - bit)) & 1 else 0
            pattern = np.tile(col_vals.reshape(-1, 1), (1, width))  # height x width
        
        patterns.append(pattern)
    
    return patterns, n_bits


class GrayCodeAcquisition:
    """
    Dense geometry acquisition using Gray Code structured light.
    
    Projects binary stripe patterns to establish per-pixel correspondence
    between projector and camera coordinates. Works on non-planar surfaces.
    """
    
    def __init__(self, capture_system, settle_time=0.3, n_flush=3):
        """
        Args:
            capture_system: CaptureSystem instance with projector and camera
            settle_time: seconds to wait after projecting before capturing
            n_flush: number of frames to discard (flush camera buffer)
        """
        self.system = capture_system
        self.settle_time = settle_time
        self.n_flush = n_flush
        
        # Get content area dimensions from system
        non_zero = np.nonzero(self.system.orig_img)
        a, b = non_zero[0].min(), non_zero[0].max()
        c, d = non_zero[1].min(), non_zero[1].max()
        self.content_w = d - c + 1
        self.content_h = b - a + 1
        
        # Results
        self.proj_x_map = None  # cam_h x cam_w -> projector x
        self.proj_y_map = None  # cam_h x cam_w -> projector y
        self.valid_mask = None  # which camera pixels are in projection area
    
    def _project_and_capture(self, pattern_2d):
        """
        Project a 2D grayscale pattern and capture the camera frame.
        
        Args:
            pattern_2d: HxW uint8 array (content to project)
        
        Returns:
            gray_frame: captured grayscale frame from camera
        """
        # Convert to 3-channel RGB for plot_on_screen
        pattern_rgb = np.stack([pattern_2d] * 3, axis=-1)
        
        self.system.plot_on_screen(pattern_rgb)
        time.sleep(self.settle_time)
        
        # Flush camera buffer
        for _ in range(self.n_flush):
            self.system.cap.read()
        
        # Capture
        ret, frame = self.system.cap.read()
        if not ret or frame is None:
            raise RuntimeError("Failed to capture frame")
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray
    
    def run_acquisition(self, verbose=True):
        """
        Run the full Gray Code acquisition sequence.
        
        Projects all patterns, captures responses, decodes correspondence map.
        
        Args:
            verbose: if True, show progress and intermediate results
            
        Returns:
            proj_x_map: (cam_h, cam_w) array - projector X for each camera pixel
            proj_y_map: (cam_h, cam_w) array - projector Y for each camera pixel  
            valid_mask: (cam_h, cam_w) bool array - which pixels are valid
        """
        # Step 1: Capture all-white and all-black for masking
        if verbose:
            print("Capturing reference frames (white/black)...")
        
        white_pattern = np.ones((self.content_h, self.content_w), dtype=np.uint8) * 255
        black_pattern = np.zeros((self.content_h, self.content_w), dtype=np.uint8)
        
        white_frame = self._project_and_capture(white_pattern)
        black_frame = self._project_and_capture(black_pattern)
        self.white_frame = white_frame
        self.black_frame = black_frame
        
        # Compute valid projection mask in camera space
        diff = white_frame.astype(np.float32) - black_frame.astype(np.float32)
        raw_mask = diff > 50  # threshold for "this pixel sees the projection"
        
        # Clean up mask: remove isolated pixels and fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)
        # Erode to avoid noisy edges
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean_mask = cv2.erode(clean_mask, erode_kernel, iterations=2)
        self.valid_mask = clean_mask.astype(bool)
        
        if verbose:
            n_valid = self.valid_mask.sum()
            print(f"  Valid projection pixels in camera: {n_valid}")
            plt.figure(figsize=(12, 4))
            plt.subplot(1, 3, 1); plt.imshow(white_frame, cmap='gray'); plt.title('White projected')
            plt.subplot(1, 3, 2); plt.imshow(black_frame, cmap='gray'); plt.title('Black projected')
            plt.subplot(1, 3, 3); plt.imshow(self.valid_mask, cmap='gray'); plt.title(f'Valid mask ({n_valid} px)')
            plt.tight_layout(); plt.show()
        
        # Step 2: Generate and project X patterns (vertical stripes → encode columns)
        # Patterns are already at content dimensions, no resize needed
        x_patterns, n_bits_x = _generate_gray_code_patterns(self.content_w, self.content_h, axis='x')
        y_patterns, n_bits_y = _generate_gray_code_patterns(self.content_w, self.content_h, axis='y')
        
        if verbose:
            print(f"Content area: {self.content_w}x{self.content_h}")
            print(f"X patterns: {n_bits_x} bits ({len(x_patterns)} patterns)")
            print(f"Y patterns: {n_bits_y} bits ({len(y_patterns)} patterns)")
            total = 2 * (len(x_patterns) + len(y_patterns))
            print(f"Total patterns to project: {total} remaining")
        
        cam_h, cam_w = white_frame.shape[:2]
        
        # Capture X patterns (positive and inverse)
        x_captured = []
        x_captured_inv = []
        for i, pat in enumerate(x_patterns):
            if verbose:
                print(f"  X pattern {i+1}/{n_bits_x}...", end=' ')
            
            frame_pos = self._project_and_capture(pat)
            frame_neg = self._project_and_capture(255 - pat)
            
            x_captured.append(frame_pos)
            x_captured_inv.append(frame_neg)
            
            if verbose:
                print("done")
        
        # Capture Y patterns (positive and inverse)
        y_captured = []
        y_captured_inv = []
        for i, pat in enumerate(y_patterns):
            if verbose:
                print(f"  Y pattern {i+1}/{n_bits_y}...", end=' ')
            
            frame_pos = self._project_and_capture(pat)
            frame_neg = self._project_and_capture(255 - pat)
            
            y_captured.append(frame_pos)
            y_captured_inv.append(frame_neg)
            
            if verbose:
                print("done")
        
        # Step 3: Decode with robust thresholding
        if verbose:
            print("Decoding correspondence map...")
        
        # Decode X (column) for each camera pixel
        gray_code_x = np.zeros((cam_h, cam_w), dtype=np.int32)
        for bit in range(n_bits_x):
            pos = x_captured[bit].astype(np.float32)
            neg = x_captured_inv[bit].astype(np.float32)
            bit_val = (pos > neg).astype(np.int32)
            gray_code_x |= (bit_val << (n_bits_x - 1 - bit))
        
        # Decode Y (row)
        gray_code_y = np.zeros((cam_h, cam_w), dtype=np.int32)
        for bit in range(n_bits_y):
            pos = y_captured[bit].astype(np.float32)
            neg = y_captured_inv[bit].astype(np.float32)
            bit_val = (pos > neg).astype(np.int32)
            gray_code_y |= (bit_val << (n_bits_y - 1 - bit))
        
        # Convert Gray code back to binary
        self.proj_x_map = self._gray_to_binary(gray_code_x, n_bits_x)
        self.proj_y_map = self._gray_to_binary(gray_code_y, n_bits_y)
        
        # Clamp to valid range
        self.proj_x_map = np.clip(self.proj_x_map, 0, self.content_w - 1)
        self.proj_y_map = np.clip(self.proj_y_map, 0, self.content_h - 1)
        
        # Apply median filter to remove salt-and-pepper decoding errors
        from scipy.ndimage import median_filter
        proj_x_filtered = median_filter(self.proj_x_map.astype(np.float64), size=5)
        proj_y_filtered = median_filter(self.proj_y_map.astype(np.float64), size=5)
        self.proj_x_map[self.valid_mask] = np.clip(
            proj_x_filtered[self.valid_mask].astype(np.int32), 0, self.content_w - 1)
        self.proj_y_map[self.valid_mask] = np.clip(
            proj_y_filtered[self.valid_mask].astype(np.int32), 0, self.content_h - 1)
        
        # Zero out invalid pixels
        self.proj_x_map[~self.valid_mask] = -1
        self.proj_y_map[~self.valid_mask] = -1
        
        if verbose:
            plt.figure(figsize=(12, 4))
            plt.subplot(1, 3, 1)
            disp_x = self.proj_x_map.astype(np.float32).copy()
            disp_x[~self.valid_mask] = np.nan
            plt.imshow(disp_x, cmap='jet'); plt.colorbar(); plt.title('Proj X map')
            plt.subplot(1, 3, 2)
            disp_y = self.proj_y_map.astype(np.float32).copy()
            disp_y[~self.valid_mask] = np.nan
            plt.imshow(disp_y, cmap='jet'); plt.colorbar(); plt.title('Proj Y map')
            plt.subplot(1, 3, 3)
            plt.imshow(self.valid_mask, cmap='gray'); plt.title('Valid mask')
            plt.tight_layout(); plt.show()
            
            print(f"Acquisition complete!")
            print(f"  X range: [{self.proj_x_map[self.valid_mask].min()}, {self.proj_x_map[self.valid_mask].max()}]")
            print(f"  Y range: [{self.proj_y_map[self.valid_mask].min()}, {self.proj_y_map[self.valid_mask].max()}]")
        
        return self.proj_x_map, self.proj_y_map, self.valid_mask
    
    def _gray_to_binary(self, gray_code, n_bits):
        """Convert Gray code array to binary."""
        binary = gray_code.copy()
        mask = binary >> 1
        while mask.any():
            binary ^= mask
            mask >>= 1
        return binary
    
    def simulate_projection(self, image):
        """
        Given an image, simulate how it would look when projected onto the
        surface and captured by the camera.
        
        Args:
            image: (H, W, 3) uint8 RGB image to "project"
            
        Returns:
            simulated: (cam_h, cam_w, 3) what the camera would see
        """
        if self.proj_x_map is None:
            raise RuntimeError("Run run_acquisition() first")
        
        # Resize image to content area dimensions
        img_resized = cv2.resize(image, (self.content_w, self.content_h),
                                  interpolation=cv2.INTER_LINEAR)
        
        cam_h, cam_w = self.proj_x_map.shape
        simulated = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)
        
        # For each valid camera pixel, look up which projector pixel maps to it
        valid_y, valid_x = np.where(self.valid_mask)
        proj_xs = self.proj_x_map[valid_y, valid_x]
        proj_ys = self.proj_y_map[valid_y, valid_x]
        
        # Clip to valid range
        proj_xs = np.clip(proj_xs, 0, self.content_w - 1)
        proj_ys = np.clip(proj_ys, 0, self.content_h - 1)
        
        simulated[valid_y, valid_x] = img_resized[proj_ys, proj_xs]
        
        return simulated
    
    def get_remap_arrays(self):
        """
        Get OpenCV remap-compatible arrays for fast warping.
        
        Returns:
            map_x: float32 array for cv2.remap (projector X coords)
            map_y: float32 array for cv2.remap (projector Y coords)
        """
        if self.proj_x_map is None:
            raise RuntimeError("Run run_acquisition() first")
        
        map_x = self.proj_x_map.astype(np.float32).copy()
        map_y = self.proj_y_map.astype(np.float32).copy()
        
        # Set invalid pixels to -1 so remap ignores them
        map_x[~self.valid_mask] = -1
        map_y[~self.valid_mask] = -1
        
        return map_x, map_y
    
    def simulate_projection_fast(self, image):
        """
        Fast simulation using cv2.remap.
        
        Args:
            image: (H, W, 3) uint8 image to simulate projecting
            
        Returns:
            simulated: (cam_h, cam_w, 3) simulated camera capture
        """
        if self.proj_x_map is None:
            raise RuntimeError("Run run_acquisition() first")
        
        img_resized = cv2.resize(image, (self.content_w, self.content_h),
                                  interpolation=cv2.INTER_LINEAR)
        
        map_x, map_y = self.get_remap_arrays()
        
        simulated = cv2.remap(img_resized, map_x, map_y,
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))
        return simulated
    
    def save(self, path):
        """Save the acquisition result to a file."""
        save_dict = dict(
            proj_x_map=self.proj_x_map,
            proj_y_map=self.proj_y_map,
            valid_mask=self.valid_mask,
            content_w=self.content_w,
            content_h=self.content_h,
        )
        if hasattr(self, 'white_frame') and self.white_frame is not None:
            save_dict['white_frame'] = self.white_frame
            save_dict['black_frame'] = self.black_frame
        np.savez(path, **save_dict)
        print(f"Saved to {path}")
    
    def load(self, path):
        """Load a previous acquisition result."""
        data = np.load(path)
        self.proj_x_map = data['proj_x_map']
        self.proj_y_map = data['proj_y_map']
        self.valid_mask = data['valid_mask']
        self.content_w = int(data['content_w'])
        self.content_h = int(data['content_h'])
        if 'white_frame' in data:
            self.white_frame = data['white_frame']
            self.black_frame = data['black_frame']
        print(f"Loaded from {path}")


class PhotometricCalibration:
    """
    Per-pixel photometric calibration for projector-camera systems.
    
    Projects a set of known uniform color patterns, captures the camera
    response, and fits a per-pixel affine color model:
    
        captured_rgb = M_3x3 @ projected_rgb + b_3x1
    
    This captures projector gamma, color cross-talk between channels,
    surface albedo/reflectance, and ambient light — all in one model.
    
    Combined with GrayCodeAcquisition's geometric maps, this enables
    full scene simulation (geometry + photometry).
    """
    
    def __init__(self, geo_acquisition, settle_time=0.4, n_flush=3):
        """
        Args:
            geo_acquisition: GrayCodeAcquisition instance (must have valid maps)
            settle_time: seconds to wait after projecting before capturing
            n_flush: number of frames to flush from camera buffer
        """
        self.acq = geo_acquisition
        self.system = geo_acquisition.system
        self.settle_time = settle_time
        self.n_flush = n_flush
        
        if self.acq.proj_x_map is None:
            raise RuntimeError("Run or load geometry acquisition first")
        
        # Photometric model: per-pixel 3x3 matrix M and 3x1 bias b
        # captured = M @ projected + b  (in camera space)
        self.M = None  # (cam_h, cam_w, 3, 3)
        self.b = None  # (cam_h, cam_w, 3)
        
        # Nonlinear model fields
        self.response_lut = None   # (n_valid, 3, n_gray) per-pixel per-channel response
        self.response_inputs = None  # (n_gray,) input gray levels
        self.channel_weights = None  # (cam_h, cam_w, 3, 3) per-pixel channel weights
        self.ambient = None        # (cam_h, cam_w, 3) ambient/black level
    
    def _project_and_capture_rgb(self, pattern_rgb):
        """Project an RGB pattern and capture the result."""
        self.system.plot_on_screen(pattern_rgb)
        time.sleep(self.settle_time)
        for _ in range(self.n_flush):
            self.system.cap.read()
        ret, frame = self.system.cap.read()
        if not ret or frame is None:
            raise RuntimeError("Failed to capture frame")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    def run_calibration(self, n_gray_levels=5, verbose=True):
        """
        Run photometric calibration by projecting known color patterns.
        
        Projects uniform patterns at multiple intensity levels for each
        channel combination, captures the camera response, and fits a
        per-pixel affine model via least squares.
        
        Args:
            n_gray_levels: number of gray intensity levels (including 0 and 255)
            verbose: show progress and results
            
        Returns:
            M: (cam_h, cam_w, 3, 3) per-pixel color mixing matrix
            b: (cam_h, cam_w, 3) per-pixel ambient/bias
        """
        content_h, content_w = self.acq.content_h, self.acq.content_w
        
        # Build calibration pattern set:
        # - Gray levels at multiple intensities (captures overall response)
        # - Pure R, G, B at multiple intensities (captures cross-talk)
        gray_vals = np.linspace(0, 255, n_gray_levels).astype(np.uint8)
        
        patterns = []  # list of (R, G, B) tuples (uniform values)
        
        # Gray levels: R=G=B
        for v in gray_vals:
            patterns.append((v, v, v))
        
        # Pure channels at ~50% and 100%
        for intensity in [128, 255]:
            patterns.append((intensity, 0, 0))  # Red
            patterns.append((0, intensity, 0))  # Green
            patterns.append((0, 0, intensity))  # Blue
        
        # Mixed pairs at 50%
        patterns.append((128, 128, 0))   # Yellow
        patterns.append((128, 0, 128))   # Magenta
        patterns.append((0, 128, 128))   # Cyan
        
        # Deduplicate
        patterns = list(dict.fromkeys(patterns))
        
        N = len(patterns)
        if verbose:
            print(f"Photometric calibration: {N} patterns to project")
        
        cam_h, cam_w = self.acq.valid_mask.shape
        
        # Capture all patterns
        projected_values = np.zeros((N, 3), dtype=np.float32)  # what we sent
        captured_frames = np.zeros((N, cam_h, cam_w, 3), dtype=np.float32)
        
        for i, (r, g, b_val) in enumerate(patterns):
            if verbose:
                print(f"  Pattern {i+1}/{N}: RGB=({r},{g},{b_val})...", end=' ')
            
            # Create uniform pattern at content dimensions
            pat = np.zeros((content_h, content_w, 3), dtype=np.uint8)
            pat[:, :] = [r, g, b_val]
            
            frame = self._project_and_capture_rgb(pat)
            
            projected_values[i] = [r / 255.0, g / 255.0, b_val / 255.0]
            captured_frames[i] = frame.astype(np.float32) / 255.0
            
            if verbose:
                print("done")
        
        if verbose:
            print("Fitting per-pixel affine model...")
        
        # Fit per-pixel model: captured = M @ projected + b
        # We have N equations per pixel. Reformulate as augmented system:
        #   captured = [projected, 1] @ W   where W = [M^T; b^T] is 4x3
        # Solve via least squares: W = (X^T X)^{-1} X^T Y
        
        mask = self.acq.valid_mask
        n_valid = mask.sum()
        
        # Build X matrix: (N, 4) — projected values + bias column
        X = np.hstack([projected_values, np.ones((N, 1), dtype=np.float32)])  # (N, 4)
        
        # XtX: (4, 4) — same for all pixels since patterns are uniform
        XtX = X.T @ X  # (4, 4)
        XtX_inv = np.linalg.inv(XtX + 1e-6 * np.eye(4, dtype=np.float32))  # regularized
        
        # For each valid pixel, compute XtY = X^T @ Y_pixel, then W = XtX_inv @ XtY
        # Y_pixel: (N, 3) = captured values at that pixel across all patterns
        
        self.M = np.zeros((cam_h, cam_w, 3, 3), dtype=np.float32)
        self.b = np.zeros((cam_h, cam_w, 3), dtype=np.float32)
        
        # Vectorized: reshape captured to (N, n_valid_pixels, 3)
        valid_y, valid_x = np.where(mask)
        Y_valid = captured_frames[:, valid_y, valid_x, :]  # (N, n_valid, 3)
        
        # XtY for all valid pixels at once: (4, N) @ (N, n_valid, 3) -> (4, n_valid, 3)
        XtY_all = np.einsum('kn,npc->kpc', X.T, Y_valid)  # (4, n_valid, 3)
        
        # W = XtX_inv @ XtY_all: (4, 4) @ (4, n_valid, 3) -> (4, n_valid, 3)
        W_all = np.einsum('ij,jpc->ipc', XtX_inv, XtY_all)  # (4, n_valid, 3)
        
        # W[0:3, :, :] = M^T, W[3, :, :] = b
        # M^T is (3, n_valid, 3) -> for each pixel M is 3x3 where M[i,j] = W[j, pixel, i]
        self.M[valid_y, valid_x] = W_all[:3].transpose(1, 0, 2)  # (n_valid, 3, 3)
        self.b[valid_y, valid_x] = W_all[3].T.T  # (n_valid, 3)
        
        if verbose:
            # Show fit quality on a few test patterns
            print(f"  Calibration complete: {n_valid} pixels fitted")
            print(f"  M range: [{self.M[mask].min():.3f}, {self.M[mask].max():.3f}]")
            print(f"  b range: [{self.b[mask].min():.3f}, {self.b[mask].max():.3f}]")
            
            # Visualize the diagonal of M (per-channel gain) and ambient
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
            ch_names = ['Red', 'Green', 'Blue']
            for c in range(3):
                gain = self.M[:, :, c, c].copy()
                gain[~mask] = np.nan
                im = axes[0, c].imshow(gain, cmap='hot')
                axes[0, c].set_title(f'{ch_names[c]} gain (M[{c},{c}])')
                plt.colorbar(im, ax=axes[0, c])
                
                amb = self.b[:, :, c].copy()
                amb[~mask] = np.nan
                im = axes[1, c].imshow(amb, cmap='viridis')
                axes[1, c].set_title(f'{ch_names[c]} ambient (b[{c}])')
                plt.colorbar(im, ax=axes[1, c])
            plt.suptitle('Photometric Calibration - Per-pixel gains & ambient')
            plt.tight_layout()
            plt.show()
        
        return self.M, self.b
    
    def simulate_full(self, image):
        """
        Full scene simulation: geometry warp + photometric transform.
        
        1. Resize image to projector content area
        2. Warp using geometric correspondence maps (cv2.remap)
        3. Apply per-pixel photometric model: out = M @ warped + b
        
        Args:
            image: (H, W, 3) uint8 RGB image to simulate projecting
            
        Returns:
            simulated: (cam_h, cam_w, 3) uint8 RGB — predicted camera capture
        """
        if self.M is None:
            raise RuntimeError("Run run_calibration() first")
        
        # Step 1: Geometric warp (same as acq.simulate_projection_fast)
        img_resized = cv2.resize(image, (self.acq.content_w, self.acq.content_h),
                                  interpolation=cv2.INTER_LINEAR)
        
        map_x, map_y = self.acq.get_remap_arrays()
        warped = cv2.remap(img_resized, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0, 0, 0))
        
        # Step 2: Photometric transform
        # warped is uint8, convert to [0,1] float
        warped_f = warped.astype(np.float32) / 255.0
        
        # Apply per-pixel affine: out[y,x] = M[y,x] @ warped_f[y,x] + b[y,x]
        # Vectorized: (H, W, 3, 3) @ (H, W, 3, 1) -> (H, W, 3, 1)
        simulated_f = np.einsum('hwij,hwj->hwi', self.M, warped_f) + self.b
        
        # Clip and convert back to uint8
        simulated = np.clip(simulated_f * 255.0, 0, 255).astype(np.uint8)
        
        # Zero out invalid pixels
        simulated[~self.acq.valid_mask] = 0
        
        return simulated
    
    def save(self, path):
        """Save the photometric calibration."""
        if self.M is None and self.response_lut is None:
            raise RuntimeError("No calibration to save")
        save_dict = {}
        if self.M is not None:
            save_dict['M'] = self.M
            save_dict['b'] = self.b
        if self.response_lut is not None:
            save_dict['response_lut'] = self.response_lut
            save_dict['response_inputs'] = self.response_inputs
            save_dict['channel_weights'] = self.channel_weights
            save_dict['ambient'] = self.ambient
        np.savez(path, **save_dict)
        print(f"Photometric calibration saved to {path}")
    
    def load(self, path):
        """Load a saved photometric calibration."""
        data = np.load(path)
        if 'M' in data:
            self.M = data['M']
            self.b = data['b']
        if 'response_lut' in data:
            self.response_lut = data['response_lut']
            self.response_inputs = data['response_inputs']
            self.channel_weights = data['channel_weights']
            self.ambient = data['ambient']
        print(f"Photometric calibration loaded from {path}")
    
    def run_calibration_nonlinear(self, n_gray_levels=17, verbose=True):
        """
        Two-stage nonlinear photometric calibration (like interp_comp_torch.py).
        
        Stage 1: Per-pixel per-channel nonlinear response curves.
            Projects many gray levels to capture the projector gamma curve
            and surface reflectance at each camera pixel. Stored as piecewise
            linear interpolation tables.
        
        Stage 2: Per-pixel 3x3 color mixing matrix V.
            Projects pure R, G, B patterns to estimate cross-channel bleed
            after the nonlinear response has been accounted for.
        
        Simulation pipeline:
            geometric_warp → per-channel nonlinear response → 3x3 color mixing
        
        Args:
            n_gray_levels: number of gray intensity levels (more = denser curves)
            verbose: show progress and results
        """
        content_h, content_w = self.acq.content_h, self.acq.content_w
        cam_h, cam_w = self.acq.valid_mask.shape
        mask = self.acq.valid_mask
        valid_y, valid_x = np.where(mask)
        n_valid = mask.sum()
        
        # ================================================================
        # Stage 1: Capture nonlinear response curves via gray levels
        # ================================================================
        gray_vals = np.linspace(0, 255, n_gray_levels).astype(np.uint8)
        
        if verbose:
            print(f"Stage 1: Nonlinear response curves ({n_gray_levels} gray levels)")
        
        # captured_grays: (n_gray_levels, n_valid, 3) — per-pixel per-channel response
        captured_grays = np.zeros((n_gray_levels, n_valid, 3), dtype=np.float32)
        
        for i, v in enumerate(gray_vals):
            if verbose:
                print(f"  Gray {i+1}/{n_gray_levels}: intensity={v}...", end=' ')
            pat = np.full((content_h, content_w, 3), v, dtype=np.uint8)
            frame = self._project_and_capture_rgb(pat)
            frame_f = frame.astype(np.float32) / 255.0
            captured_grays[i] = frame_f[valid_y, valid_x]  # (n_valid, 3)
            if verbose:
                print("done")
        
        # Store response LUT: input_values (n_gray,) and output (n_valid, 3, n_gray)
        self.response_inputs = gray_vals.astype(np.float32) / 255.0  # (n_gray,)
        # response_lut[pixel, channel, level] = captured value
        self.response_lut = captured_grays.transpose(1, 2, 0)  # (n_valid, 3, n_gray)
        
        # Ambient = response at gray=0
        self.ambient = np.zeros((cam_h, cam_w, 3), dtype=np.float32)
        self.ambient[valid_y, valid_x] = captured_grays[0]  # (n_valid, 3)
        
        if verbose:
            print(f"  Response curves captured for {n_valid} pixels")
        
        # ================================================================
        # Stage 2: Color mixing matrix V via pure R, G, B patterns
        # ================================================================
        if verbose:
            print("Stage 2: Color mixing matrix (R/G/B patterns)")
        
        # Project pure R, G, B at multiple intensities
        color_intensities = [64, 128, 192, 255]
        color_patterns = []  # (intensity, channel_index)
        for intensity in color_intensities:
            for ch in range(3):
                color_patterns.append((intensity, ch))
        
        n_color = len(color_patterns)
        
        # For each pure-channel pattern, capture response.
        captured_color = np.zeros((n_color, n_valid, 3), dtype=np.float32)
        
        for i, (intensity, ch) in enumerate(color_patterns):
            if verbose:
                ch_name = ['R', 'G', 'B'][ch]
                print(f"  Color {i+1}/{n_color}: {ch_name}={intensity}...", end=' ')
            
            pat = np.zeros((content_h, content_w, 3), dtype=np.uint8)
            pat[:, :, ch] = intensity
            frame = self._project_and_capture_rgb(pat)
            frame_f = frame.astype(np.float32) / 255.0
            captured_color[i] = frame_f[valid_y, valid_x]  # (n_valid, 3)
            
            if verbose:
                print("done")
        
        # Channel weights approach:
        # Gray response g_c(v) = response_lut[pixel,c,v] - ambient_c captures the
        # TOTAL response of camera channel c when ALL projector channels are at v.
        # Under the shared-gamma assumption (all projector channels have same gamma):
        #   g_c(v) = f(v) * (V[c,0] + V[c,1] + V[c,2])
        # For pure R at intensity I:
        #   pure_R_c - ambient_c = f(I) * V[c,0] = w_R_c * g_c(I)
        # where w_R_c = V[c,0] / sum(V[c,:]) is the channel weight.
        #
        # Forward model for arbitrary (r,g,b):
        #   captured_c = w_R_c * g_c(r) + w_G_c * g_c(g) + w_B_c * g_c(b) + ambient_c
        # where g_c(.) is interpolated from the gray response curves.
        
        ambient_valid = self.ambient[valid_y, valid_x]  # (n_valid, 3)
        
        if verbose:
            print("  Estimating per-pixel channel weights...")
        
        # For each pure-channel capture, compute the ratio to the gray response
        # channel_weights: (n_valid, 3, 3) — [pixel, camera_ch, projector_ch]
        # w[c, c'] = (pure_c'_captured_c - ambient_c) / g_c(I)
        
        # Accumulate numerator and denominator across intensities for stable estimate
        weight_num = np.zeros((n_valid, 3, 3), dtype=np.float64)
        weight_den = np.zeros((n_valid, 3, 3), dtype=np.float64)
        
        for i, (intensity, proj_ch) in enumerate(color_patterns):
            input_val = intensity / 255.0
            
            # Interpolate gray response at this intensity for all pixels, all camera channels
            idx = np.searchsorted(self.response_inputs, input_val, side='right')
            idx = np.clip(idx, 1, len(self.response_inputs) - 1)
            x0 = self.response_inputs[idx - 1]
            x1 = self.response_inputs[idx]
            alpha = (input_val - x0) / (x1 - x0 + 1e-8)
            
            for cam_ch in range(3):
                y0 = self.response_lut[:, cam_ch, idx - 1]  # (n_valid,)
                y1 = self.response_lut[:, cam_ch, idx]
                g_at_I = (y0 + alpha * (y1 - y0)) - ambient_valid[:, cam_ch]  # (n_valid,)
                
                pure_response = captured_color[i, :, cam_ch] - ambient_valid[:, cam_ch]  # (n_valid,)
                
                # Accumulate: w = sum(pure * g) / sum(g * g)  (weighted least squares)
                weight_num[:, cam_ch, proj_ch] += pure_response * g_at_I
                weight_den[:, cam_ch, proj_ch] += g_at_I * g_at_I
        
        # Compute weights with stability
        channel_weights_valid = weight_num / (weight_den + 1e-8)
        
        # Clip to reasonable range and normalize so weights sum to ~1 per camera channel
        channel_weights_valid = np.clip(channel_weights_valid, -0.5, 1.5)
        row_sums = channel_weights_valid.sum(axis=2, keepdims=True)
        row_sums = np.clip(row_sums, 0.1, None)
        channel_weights_valid = channel_weights_valid / row_sums
        
        self.channel_weights = np.zeros((cam_h, cam_w, 3, 3), dtype=np.float32)
        self.channel_weights[valid_y, valid_x] = channel_weights_valid.astype(np.float32)
        
        if verbose:
            print(f"  Channel weights shape: {channel_weights_valid.shape}")
            mean_w = channel_weights_valid.mean(axis=0)
            print(f"  Mean weights (cam_ch x proj_ch):")
            print(f"    R_cam: R={mean_w[0,0]:.3f} G={mean_w[0,1]:.3f} B={mean_w[0,2]:.3f}")
            print(f"    G_cam: R={mean_w[1,0]:.3f} G={mean_w[1,1]:.3f} B={mean_w[1,2]:.3f}")
            print(f"    B_cam: R={mean_w[2,0]:.3f} G={mean_w[2,1]:.3f} B={mean_w[2,2]:.3f}")
            
            # Visualize
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
            ch_names = ['Red', 'Green', 'Blue']
            for c in range(3):
                # Response curve: show mean across pixels
                mean_response = self.response_lut[:, c, :].mean(axis=0)
                axes[0, c].plot(self.response_inputs * 255, mean_response * 255, 'o-')
                axes[0, c].plot([0, 255], [0, 255], 'k--', alpha=0.3, label='linear')
                axes[0, c].set_title(f'{ch_names[c]} response curve')
                axes[0, c].set_xlabel('Projected')
                axes[0, c].set_ylabel('Captured')
                axes[0, c].legend()
                
                # Channel weight diagonal (how much of gray is from same proj channel)
                w_diag = self.channel_weights[:, :, c, c].copy()
                w_diag[~mask] = np.nan
                im = axes[1, c].imshow(w_diag, cmap='hot')
                axes[1, c].set_title(f'{ch_names[c]} self-weight w[{c},{c}]')
                plt.colorbar(im, ax=axes[1, c])
            
            plt.suptitle('Nonlinear Photometric Calibration')
            plt.tight_layout()
            plt.show()
    
    def simulate_full_nonlinear(self, image):
        """
        Full scene simulation with nonlinear response curves + channel weights.
        
        Forward model per pixel, per camera channel c:
            captured_c = w[c,R]*g_c(r) + w[c,G]*g_c(g) + w[c,B]*g_c(b) + ambient_c
        
        where g_c(v) = gray_response_c(v) - ambient_c is the gray response curve 
        minus ambient, and w are channel weights that decompose the gray response
        into per-projector-channel contributions.
        
        Args:
            image: (H, W, 3) uint8 RGB image to simulate projecting
            
        Returns:
            simulated: (cam_h, cam_w, 3) uint8 RGB — predicted camera capture
        """
        if self.response_lut is None:
            raise RuntimeError("Run run_calibration_nonlinear() first")
        
        # Step 1: Geometric warp
        img_resized = cv2.resize(image, (self.acq.content_w, self.acq.content_h),
                                  interpolation=cv2.INTER_LINEAR)
        map_x, map_y = self.acq.get_remap_arrays()
        warped = cv2.remap(img_resized, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0, 0, 0))
        warped_f = warped.astype(np.float32) / 255.0  # (cam_h, cam_w, 3) in [0,1]
        
        mask = self.acq.valid_mask
        valid_y, valid_x = np.where(mask)
        n_valid = mask.sum()
        
        warped_valid = warped_f[valid_y, valid_x]  # (n_valid, 3)
        ambient_valid = self.ambient[valid_y, valid_x]  # (n_valid, 3)
        weights_valid = self.channel_weights[valid_y, valid_x]  # (n_valid, 3, 3)
        
        # Step 2: For each of the 3 projected channels (R,G,B input values),
        # evaluate the gray response curve g_c at that input value
        x_grid = self.response_inputs  # (n_gray,)
        
        # g_values: (n_valid, 3_cam_ch, 3_proj_ch) = g_c(projected_c') for each proj channel
        g_values = np.zeros((n_valid, 3, 3), dtype=np.float32)
        
        for proj_ch in range(3):
            inputs = warped_valid[:, proj_ch]  # (n_valid,) — projected value for this channel
            
            idx = np.searchsorted(x_grid, inputs, side='right')
            idx = np.clip(idx, 1, len(x_grid) - 1)
            x0 = x_grid[idx - 1]
            x1 = x_grid[idx]
            alpha = (inputs - x0) / (x1 - x0 + 1e-8)
            
            for cam_ch in range(3):
                y_grid = self.response_lut[:, cam_ch, :]  # (n_valid, n_gray)
                y0 = y_grid[np.arange(n_valid), idx - 1]
                y1 = y_grid[np.arange(n_valid), idx]
                # g_c(v) = response_c(v) - ambient_c
                g_values[:, cam_ch, proj_ch] = (y0 + alpha * (y1 - y0)) - ambient_valid[:, cam_ch]
        
        # Step 3: Apply channel weights and add ambient
        # captured_c = sum over c' of w[c,c'] * g_c(projected_c') + ambient_c
        result = np.einsum('pcj,pcj->pc', weights_valid, g_values) + ambient_valid
        
        # Build output
        cam_h, cam_w = mask.shape
        simulated_f = np.zeros((cam_h, cam_w, 3), dtype=np.float32)
        simulated_f[valid_y, valid_x] = result
        
        simulated = np.clip(simulated_f * 255.0, 0, 255).astype(np.uint8)
        simulated[~mask] = 0
        
        return simulated
