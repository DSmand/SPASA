"""
acoustics_engine.py — Core acoustic simulation engine.

Handles:
  - Parametric room impulse response (RIR) synthesis via image-source method
  - Material absorption / scattering library (including experimental bio-materials)
  - Distance attenuation + air absorption
  - Convolution with user-supplied IRs
  - Path interpolation & per-segment processing
"""

import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import math, json, os, copy

# ---------------------------------------------------------------------------
# MATERIAL DATABASE
# ---------------------------------------------------------------------------
# Each material is a dict:
#   absorption_coeffs : {freq_band_label: float}   Sabine absorption 0–1
#   scattering        : float                      0–1 surface scattering
#   description       : str
# Frequency bands (Hz) used for absorption: 125 250 500 1k 2k 4k 8k
# ---------------------------------------------------------------------------

FREQ_BANDS = [125, 250, 500, 1000, 2000, 4000, 8000]

MATERIALS = {
    # ── standard architectural ──────────────────────────────────────────────
    "concrete": {
        "absorption_coeffs": {125:0.01, 250:0.02, 500:0.02, 1000:0.03, 2000:0.04, 4000:0.05, 8000:0.06},
        "scattering": 0.2,
        "description": "Bare concrete / masonry"
    },
    "brick": {
        "absorption_coeffs": {125:0.03, 250:0.03, 500:0.04, 1000:0.05, 2000:0.06, 4000:0.07, 8000:0.08},
        "scattering": 0.25,
        "description": "Rough brick wall"
    },
    "wood_panel": {
        "absorption_coeffs": {125:0.1, 250:0.08, 500:0.06, 1000:0.06, 2000:0.07, 4000:0.09, 8000:0.12},
        "scattering": 0.15,
        "description": "Wooden panelling"
    },
    "plaster": {
        "absorption_coeffs": {125:0.02, 250:0.03, 500:0.04, 1000:0.05, 2000:0.06, 4000:0.08, 8000:0.09},
        "scattering": 0.1,
        "description": "Smooth plaster / drywall"
    },
    "glass": {
        "absorption_coeffs": {125:0.05, 250:0.04, 500:0.03, 1000:0.03, 2000:0.04, 4000:0.05, 8000:0.06},
        "scattering": 0.05,
        "description": "Glass panel / window"
    },
    "carpet": {
        "absorption_coeffs": {125:0.05, 250:0.1, 500:0.2, 1000:0.35, 2000:0.5, 4000:0.6, 8000:0.65},
        "scattering": 0.5,
        "description": "Thick carpeted floor"
    },
    "acoustic_foam": {
        "absorption_coeffs": {125:0.1, 250:0.2, 500:0.4, 1000:0.7, 2000:0.85, 4000:0.9, 8000:0.95},
        "scattering": 0.6,
        "description": "Acoustic treatment foam"
    },
    "curtain": {
        "absorption_coeffs": {125:0.04, 250:0.07, 500:0.12, 1000:0.2, 2000:0.3, 4000:0.4, 8000:0.5},
        "scattering": 0.45,
        "description": "Heavy fabric curtain"
    },
    "metal_sheet": {
        "absorption_coeffs": {125:0.01, 250:0.01, 500:0.02, 1000:0.02, 2000:0.03, 4000:0.04, 8000:0.05},
        "scattering": 0.1,
        "description": "Bare metal sheet / tin"
    },
    "tile": {
        "absorption_coeffs": {125:0.02, 250:0.02, 500:0.03, 1000:0.04, 2000:0.05, 4000:0.06, 8000:0.07},
        "scattering": 0.15,
        "description": "Ceramic / porcelain tile"
    },
    # ── experimental / bio / environmental ──────────────────────────────────
    "grass": {
        "absorption_coeffs": {125:0.1, 250:0.15, 500:0.25, 1000:0.4, 2000:0.55, 4000:0.7, 8000:0.8},
        "scattering": 0.7,
        "description": "Short grass ground (experimental)"
    },
    "foliage": {
        "absorption_coeffs": {125:0.05, 250:0.1, 500:0.2, 1000:0.35, 2000:0.55, 4000:0.7, 8000:0.85},
        "scattering": 0.8,
        "description": "Dense leafy foliage canopy (experimental)"
    },
    "flesh": {
        "absorption_coeffs": {125:0.15, 250:0.25, 500:0.4, 1000:0.55, 2000:0.65, 4000:0.72, 8000:0.78},
        "scattering": 0.55,
        "description": "Soft biological tissue surface (experimental)"
    },
    "water_surface": {
        "absorption_coeffs": {125:0.02, 250:0.02, 500:0.03, 1000:0.05, 2000:0.1, 4000:0.2, 8000:0.35},
        "scattering": 0.3,
        "description": "Calm water surface (experimental)"
    },
    "soil_earth": {
        "absorption_coeffs": {125:0.15, 250:0.2, 500:0.3, 1000:0.45, 2000:0.6, 4000:0.7, 8000:0.75},
        "scattering": 0.6,
        "description": "Loose earth / soil ground (experimental)"
    },
    "snow": {
        "absorption_coeffs": {125:0.2, 250:0.35, 500:0.55, 1000:0.7, 2000:0.82, 4000:0.88, 8000:0.92},
        "scattering": 0.75,
        "description": "Fresh snow layer (experimental)"
    },
    "bark_wood": {
        "absorption_coeffs": {125:0.12, 250:0.15, 500:0.2, 1000:0.28, 2000:0.35, 4000:0.45, 8000:0.55},
        "scattering": 0.65,
        "description": "Rough tree bark (experimental)"
    },
    "rubber": {
        "absorption_coeffs": {125:0.08, 250:0.12, 500:0.18, 1000:0.28, 2000:0.4, 4000:0.55, 8000:0.65},
        "scattering": 0.4,
        "description": "Thick rubber sheeting (experimental)"
    },
}

# ---------------------------------------------------------------------------
# HELPER: octave-band shelving filter
# ---------------------------------------------------------------------------

def design_shelving_filter(absorption_by_freq, sample_rate=44100, order=1):
    """
    Return a cascade of second-order sections (SOS) that approximate a
    frequency-dependent absorption curve.  Each octave band gets a
    low-shelf or high-shelf boost/cut.

    For simplicity we use a sequence of band-pass attenuations realised
    as cascaded 2nd-order peaking-style filters implemented via direct
    amplitude scaling in the frequency domain (applied in freq-domain
    convolution path).
    """
    # We'll return a dict that the frequency-domain path can use directly.
    return absorption_by_freq


def freq_domain_absorption(signal, absorption_coeffs, sample_rate=44100):
    """
    Apply frequency-dependent absorption in the frequency domain.
    absorption_coeffs: dict {freq_hz: absorption_0_to_1}
    Returns attenuated signal.
    """
    N = len(signal)
    freqs = np.fft.rfftfreq(N, d=1.0/sample_rate)
    S = np.fft.rfft(signal)

    # Build a smooth attenuation curve by interpolating absorption values
    band_freqs = sorted(absorption_coeffs.keys())
    band_abs   = [absorption_coeffs[f] for f in band_freqs]

    # Interpolate absorption across all FFT bins (log-frequency scale)
    log_bands = np.log10(np.array(band_freqs, dtype=float))
    log_freqs = np.log10(np.clip(freqs, 1e-6, None))  # avoid log(0)

    # Clip to range
    abs_curve = np.interp(log_freqs, log_bands, band_abs)
    # absorption = energy removed → transmission = 1 - absorption
    # Apply per-reflection: transmission factor (amplitude)
    transmission = np.sqrt(np.clip(1.0 - abs_curve, 0.0, 1.0))

    S *= transmission
    return np.fft.irfft(S, n=N)


# ---------------------------------------------------------------------------
# PARAMETRIC ROOM IMPULSE RESPONSE  (image-source approximation)
# ---------------------------------------------------------------------------

def synthesize_rir(room_dims, material_name, source_pos, listener_pos,
                   max_reflections=50, sample_rate=44100, rt60_target=None):
    """
    Generate a Room Impulse Response using a simplified image-source method.

    room_dims      : (width, depth, height) in metres
    material_name  : key into MATERIALS dict (applies to all surfaces)
    source_pos     : (x, y, z)
    listener_pos   : (x, y, z)
    max_reflections: number of image sources to consider
    sample_rate    : Hz
    rt60_target    : if set, scale the decay envelope to match this RT60

    Returns: 1-D numpy array (mono RIR)
    """
    mat = MATERIALS.get(material_name, MATERIALS["concrete"])
    absorption = mat["absorption_coeffs"]
    scattering = mat["scattering"]

    W, D, H = room_dims
    sx, sy, sz = source_pos
    lx, ly, lz = listener_pos

    # Speed of sound
    c = 343.0  # m/s

    # Maximum time for RIR (based on RT60 or a default)
    if rt60_target is None:
        # Sabine RT60 estimate
        V = W * D * H
        mean_abs = np.mean(list(absorption.values()))
        S = 2*(W*D + W*H + D*H)
        rt60_target = max(0.15 * V / (mean_abs * S + 1e-9), 0.1)

    max_time = rt60_target * 1.5  # go a bit beyond RT60
    rir_len  = int(max_time * sample_rate)
    rir      = np.zeros(rir_len)

    # --- image source enumeration ---
    # We enumerate image sources by mirror indices (nx, ny, nz)
    mean_abs = np.mean(list(absorption.values()))
    reflection_coeff = np.sqrt(max(1.0 - mean_abs, 0.01))

    count = 0
    max_order = max(2, int(np.cbrt(max_reflections)))  # order per axis

    for nx in range(-max_order, max_order+1):
        for ny in range(-max_order, max_order+1):
            for nz in range(-max_order, max_order+1):
                if count >= max_reflections:
                    break
                # Image source position
                if nx % 2 == 0:
                    isx = nx * W + sx
                else:
                    isx = nx * W + (W - sx)
                if ny % 2 == 0:
                    isy = ny * D + sy
                else:
                    isy = ny * D + (D - sy)
                if nz % 2 == 0:
                    isz = nz * H + sz
                else:
                    isz = nz * H + (H - sz)

                # Distance
                dist = math.sqrt((isx-lx)**2 + (isy-ly)**2 + (isz-lz)**2)
                if dist < 1e-6:
                    continue

                # Reflection order
                order = abs(nx) + abs(ny) + abs(nz)

                # Delay
                delay_samples = int(round(dist / c * sample_rate))
                if delay_samples >= rir_len:
                    continue

                # Amplitude: 1/r * reflection^order
                amp = (1.0 / dist) * (reflection_coeff ** order)

                # Add slight random scatter for diffuse character
                scatter_jitter = 1.0 + scattering * 0.05 * (np.random.rand() - 0.5)
                amp *= scatter_jitter

                rir[delay_samples] += amp
                count += 1
            if count >= max_reflections:
                break
        if count >= max_reflections:
            break

    # Apply exponential decay envelope
    t = np.arange(rir_len) / sample_rate
    decay = np.exp(-6.9 * t / max(rt60_target, 0.01))
    rir *= decay

    # Apply frequency-dependent absorption in freq domain
    rir = freq_domain_absorption(rir, absorption, sample_rate)

    # Normalise
    peak = np.max(np.abs(rir))
    if peak > 0:
        rir /= peak

    return rir


# ---------------------------------------------------------------------------
# AIR ABSORPTION  (ISO 9613-1 simplified)
# ---------------------------------------------------------------------------

def air_absorption_db(distance_m, freq_hz, temp_c=20, humidity_pct=50):
    """Return dB of air absorption for a given distance, frequency, conditions."""
    # Simplified model: α ≈ k * f² (high-freq approximation)
    # More accurate at audible freqs with empirical constants
    T  = temp_c + 273.15
    T0 = 293.15
    T01 = 273.16
    pa = 101.325  # kPa (standard)

    hr = humidity_pct * 10**(-(6.8346*(T01/T)**1.261 + 1.664))
    fr_O = (pa/101.325) * (24 + 4.04e4 * hr * (0.02+hr)/(0.391+hr))
    fr_N = (pa/101.325) * (T/T0)**(-0.5) * (9 + 280*hr*math.exp(-4.170*((T/T0)**(-1.0/3.0)-1)))

    f  = freq_hz
    alpha = 8.686 * f**2 * (
        1.84e-11 * (101.325/pa) * (T/T0)**0.5 +
        (T/T0)**(-2.5) * (
            0.01275 * math.exp(-2239.7/T) / (fr_O + f**2/fr_O) +
            0.1068  * math.exp(-3352.0/T) / (fr_N + f**2/fr_N)
        )
    )
    return alpha * distance_m   # dB


def apply_air_absorption(signal, distance_m, sample_rate=44100, temp_c=20, humidity_pct=50):
    """Frequency-domain air-absorption filter."""
    N = len(signal)
    freqs = np.fft.rfftfreq(N, d=1.0/sample_rate)
    S = np.fft.rfft(signal)

    attn = np.array([air_absorption_db(distance_m, max(f, 20), temp_c, humidity_pct) for f in freqs])
    gain  = 10**(-attn / 20.0)
    S    *= gain
    return np.fft.irfft(S, n=N)


# ---------------------------------------------------------------------------
# DISTANCE ATTENUATION  (inverse-square law)
# ---------------------------------------------------------------------------

def distance_attenuation(signal, distance_m, ref_distance=1.0):
    """Simple 1/r amplitude scaling relative to a reference distance."""
    ratio = ref_distance / max(distance_m, 0.01)
    return signal * ratio


# ---------------------------------------------------------------------------
# PATH INTERPOLATION
# ---------------------------------------------------------------------------

def interpolate_path(waypoints, num_steps=200):
    """
    Given a list of (x, y) waypoints, return evenly-spaced points along
    the piecewise-linear path.
    """
    if len(waypoints) < 2:
        return waypoints

    # Cumulative arc lengths
    pts  = np.array(waypoints, dtype=float)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt((diffs**2).sum(axis=1))
    cum_lens  = np.concatenate(([0], np.cumsum(seg_lens)))
    total_len = cum_lens[-1]
    if total_len < 1e-9:
        return waypoints

    # Sample at uniform intervals
    s_vals = np.linspace(0, total_len, num_steps)
    interp_x = np.interp(s_vals, cum_lens, pts[:, 0])
    interp_y = np.interp(s_vals, cum_lens, pts[:, 1])
    return list(zip(interp_x.tolist(), interp_y.tolist()))


# ---------------------------------------------------------------------------
# ROOM LAYOUT  (axis-aligned rectangles in 2-D floor plan)
# ---------------------------------------------------------------------------

class Room:
    """Represents a single room on the 2-D floor plan."""
    def __init__(self, x, y, width, height, depth_3d=3.0, material="concrete", name="Room"):
        self.x        = x          # top-left x (metres)
        self.y        = y          # top-left y (metres)
        self.width    = width      # metres
        self.height   = height     # metres (2-D plan → depth axis)
        self.depth_3d = depth_3d   # ceiling height (metres)
        self.material = material
        self.name     = name

    def contains(self, px, py):
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height

    def to_dict(self):
        return self.__dict__.copy()

    @staticmethod
    def from_dict(d):
        r = Room.__new__(Room)
        r.__dict__.update(d)
        return r


# ---------------------------------------------------------------------------
# FULL PIPELINE: source audio → path → per-segment processing → output
# ---------------------------------------------------------------------------

class SpatialProcessor:
    """
    Main processing class.

    workflow:
      1.  Load source audio
      2.  Define rooms & path (waypoints + speed)
      3.  (Optionally) load external impulse response
      4.  process() → spatially filtered output
    """

    def __init__(self, sample_rate=44100):
        self.sample_rate   = sample_rate
        self.source_audio  = None          # 1-D numpy mono
        self.rooms         = []            # list of Room
        self.path          = []            # list of (x, y) waypoints
        self.speed         = 2.0           # m/s source travel speed
        self.external_ir   = None          # 1-D numpy (loaded .wav)
        self.use_external_ir = False
        self.ir_mix        = 0.5          # 0 = synthetic only, 1 = external only
        self.air_temp      = 20.0
        self.air_humidity  = 50.0
        self.max_reflections = 60

    # -- I/O helpers --------------------------------------------------------

    def load_audio(self, filepath):
        """Load a mono WAV file (16-bit PCM or 32-bit float)."""
        import wave, struct
        with wave.open(filepath, 'rb') as wf:
            n_channels = wf.getnchannels()
            sampwidth  = wf.getsampwidth()
            self.sample_rate = wf.getframerate()
            n_frames   = wf.getnframes()
            raw        = wf.readframes(n_frames)

            if sampwidth == 2:
                fmt = f'<{n_frames * n_channels}h'
                data = np.array(struct.unpack(fmt, raw), dtype=np.float64) / 32768.0
            elif sampwidth == 4:
                fmt = f'<{n_frames * n_channels}i'
                data = np.array(struct.unpack(fmt, raw), dtype=np.float64) / 2147483648.0
            elif sampwidth == 1:
                data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 128.0 - 1.0
            else:
                raise ValueError(f"Unsupported sample width: {sampwidth}")

            # Mix to mono
            if n_channels > 1:
                data = data.reshape(-1, n_channels).mean(axis=1)
            self.source_audio = data

    def load_impulse_response(self, filepath):
        """Load an external IR WAV the same way."""
        import wave, struct
        with wave.open(filepath, 'rb') as wf:
            n_channels = wf.getnchannels()
            sampwidth  = wf.getsampwidth()
            sr         = wf.getframerate()
            n_frames   = wf.getnframes()
            raw        = wf.readframes(n_frames)

            if sampwidth == 2:
                data = np.array(struct.unpack(f'<{n_frames*n_channels}h', raw), dtype=np.float64) / 32768.0
            elif sampwidth == 4:
                data = np.array(struct.unpack(f'<{n_frames*n_channels}i', raw), dtype=np.float64) / 2147483648.0
            elif sampwidth == 1:
                data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 128.0 - 1.0
            else:
                raise ValueError(f"Unsupported sample width: {sampwidth}")

            if n_channels > 1:
                data = data.reshape(-1, n_channels).mean(axis=1)

            # Resample to match source if needed (simple linear)
            if sr != self.sample_rate:
                num_new = int(len(data) * self.sample_rate / sr)
                data = np.interp(
                    np.linspace(0, len(data)-1, num_new),
                    np.arange(len(data)),
                    data
                )
            self.external_ir = data

    # -- room helpers -------------------------------------------------------

    def find_room_at(self, x, y):
        """Return the Room containing (x,y), or None."""
        for r in self.rooms:
            if r.contains(x, y):
                return r
        return None

    # -- core processing ----------------------------------------------------

    def process(self, progress_callback=None):
        """
        Walk the source audio along the path, convolving short segments
        with the appropriate synthetic RIR (+ optional external IR blend).

        Returns the fully processed mono signal.
        """
        if self.source_audio is None:
            raise ValueError("No source audio loaded.")
        if len(self.path) < 2:
            raise ValueError("Path must have at least 2 waypoints.")

        sr = self.sample_rate
        interp_path = interpolate_path(self.path, num_steps=300)
        total_path_len = sum(
            math.sqrt((interp_path[i+1][0]-interp_path[i][0])**2 +
                      (interp_path[i+1][1]-interp_path[i][1])**2)
            for i in range(len(interp_path)-1)
        )

        travel_time = total_path_len / max(self.speed, 0.01)  # seconds
        source_len  = len(self.source_audio) / sr             # seconds
        total_time  = max(travel_time, source_len)

        # Number of processing segments
        n_segments  = min(len(interp_path)-1, 150)
        seg_dur     = total_time / n_segments
        seg_samples = int(seg_dur * sr)

        output = np.zeros(int(total_time * sr) + seg_samples * 2)

        # Pre-compute cumulative path distances for timing
        cum_dist = [0.0]
        for i in range(len(interp_path)-1):
            dx = interp_path[i+1][0]-interp_path[i][0]
            dy = interp_path[i+1][1]-interp_path[i][1]
            cum_dist.append(cum_dist[-1] + math.sqrt(dx*dx+dy*dy))

        # Cached RIRs to avoid re-synthesising for the same room repeatedly
        rir_cache = {}

        for seg_idx in range(n_segments):
            if progress_callback:
                progress_callback(seg_idx / n_segments)

            # Time range for this segment
            t_start = seg_idx * seg_dur
            t_end   = t_start + seg_dur

            # Source audio slice
            s_start = int(t_start * sr)
            s_end   = int(t_end * sr)
            if s_start >= len(self.source_audio):
                break
            s_end = min(s_end, len(self.source_audio))
            chunk = self.source_audio[s_start:s_end].copy()
            if len(chunk) == 0:
                continue

            # Position along path at mid-segment time
            mid_dist = self.speed * (t_start + seg_dur*0.5)
            # Clamp
            mid_dist = min(mid_dist, cum_dist[-1])
            # Find position
            pos_idx = np.searchsorted(cum_dist, mid_dist) - 1
            pos_idx = max(0, min(pos_idx, len(interp_path)-2))
            local_t = (mid_dist - cum_dist[pos_idx]) / max(cum_dist[pos_idx+1]-cum_dist[pos_idx], 1e-9)
            cx = interp_path[pos_idx][0] + local_t*(interp_path[pos_idx+1][0]-interp_path[pos_idx][0])
            cy = interp_path[pos_idx][1] + local_t*(interp_path[pos_idx+1][1]-interp_path[pos_idx][1])

            # Find which room we're in
            room = self.find_room_at(cx, cy)
            if room is None:
                # Outside any room – apply heavy air absorption only
                chunk = apply_air_absorption(chunk, 2.0, sr, self.air_temp, self.air_humidity)
                out_start = int(t_start * sr)
                out_end   = out_start + len(chunk)
                if out_end <= len(output):
                    output[out_start:out_end] += chunk
                continue

            # --- Synthetic RIR ---
            cache_key = (room.name, room.material, room.width, room.height, room.depth_3d)
            if cache_key not in rir_cache:
                # Use centre of room as nominal listener, source at path pos
                room_dims = (room.width, room.height, room.depth_3d)
                # Clamp source pos into room-local coordinates
                src_local = (
                    max(0.1, min(cx - room.x, room.width - 0.1)),
                    max(0.1, min(cy - room.y, room.height - 0.1)),
                    1.5  # ear height
                )
                lis_local = (room.width*0.5, room.height*0.5, 1.5)
                rir_cache[cache_key] = synthesize_rir(
                    room_dims, room.material, src_local, lis_local,
                    max_reflections=self.max_reflections,
                    sample_rate=sr
                )
            synthetic_rir = rir_cache[cache_key]

            # --- Blend with external IR if loaded ---
            if self.use_external_ir and self.external_ir is not None:
                ext_ir = self.external_ir
                # Match lengths
                max_len = max(len(synthetic_rir), len(ext_ir))
                s_pad = np.zeros(max_len); s_pad[:len(synthetic_rir)] = synthetic_rir
                e_pad = np.zeros(max_len); e_pad[:len(ext_ir)]       = ext_ir
                blend_ir = (1.0 - self.ir_mix)*s_pad + self.ir_mix*e_pad
            else:
                blend_ir = synthetic_rir

            # Convolve chunk with blended IR
            convolved = fftconvolve(chunk, blend_ir, mode='full')

            # --- Air absorption based on distance from room centre ---
            dist_to_centre = math.sqrt((cx - (room.x + room.width*0.5))**2 +
                                       (cy - (room.y + room.height*0.5))**2)
            convolved = apply_air_absorption(convolved, max(dist_to_centre, 0.1),
                                             sr, self.air_temp, self.air_humidity)

            # --- Distance attenuation ---
            convolved = distance_attenuation(convolved, max(dist_to_centre, 0.3))

            # Overlap-add into output
            out_start = int(t_start * sr)
            out_end   = out_start + len(convolved)
            if out_end > len(output):
                output = np.concatenate([output, np.zeros(out_end - len(output))])
            output[out_start:out_end] += convolved

        # Final normalisation
        peak = np.max(np.abs(output))
        if peak > 0:
            output /= peak

        return output

    # -- serialisation ------------------------------------------------------

    def save_project(self, filepath):
        """Save project state as JSON (audio paths, rooms, path, params)."""
        proj = {
            "sample_rate":      self.sample_rate,
            "rooms":            [r.to_dict() for r in self.rooms],
            "path":             self.path,
            "speed":            self.speed,
            "use_external_ir":  self.use_external_ir,
            "ir_mix":           self.ir_mix,
            "air_temp":         self.air_temp,
            "air_humidity":     self.air_humidity,
            "max_reflections":  self.max_reflections,
            "source_path":      getattr(self, '_source_path', ""),
            "ir_path":          getattr(self, '_ir_path', ""),
        }
        with open(filepath, 'w') as f:
            json.dump(proj, f, indent=2)

    def load_project(self, filepath):
        """Reload project state from JSON."""
        with open(filepath, 'r') as f:
            proj = json.load(f)
        self.sample_rate      = proj.get("sample_rate", 44100)
        self.rooms            = [Room.from_dict(d) for d in proj.get("rooms", [])]
        self.path             = proj.get("path", [])
        self.speed            = proj.get("speed", 2.0)
        self.use_external_ir  = proj.get("use_external_ir", False)
        self.ir_mix           = proj.get("ir_mix", 0.5)
        self.air_temp         = proj.get("air_temp", 20.0)
        self.air_humidity     = proj.get("air_humidity", 50.0)
        self.max_reflections  = proj.get("max_reflections", 60)
        self._source_path     = proj.get("source_path", "")
        self._ir_path         = proj.get("ir_path", "")
        # Reload audio if paths exist
        if self._source_path and os.path.exists(self._source_path):
            self.load_audio(self._source_path)
        if self._ir_path and os.path.exists(self._ir_path):
            self.load_impulse_response(self._ir_path)
