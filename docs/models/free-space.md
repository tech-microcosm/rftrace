# Free-Space Propagation

**Status:** proposed · **Implementation:** — · **Validation:** V-FS-01 (planned)

## Purpose

Amplitude, phase, and delay of a ray segment in homogeneous, lossless free space (LOS paths
and segments between interactions).

## Equations

- Friis: `P_r / P_t = G_t G_r (λ / (4π d))²`, `λ = c / f`.
- Free-space path loss: `FSPL_dB = 20 log10(4π d f / c)`.
- Complex scalar transfer for isotropic, polarization-matched antennas:
  `a(f) = (λ / (4π d)) · exp(−j k d)`, `k = 2π f / c`; delay `τ = d / c`.
- For multi-segment paths, the spreading factor follows GO divergence (for point source and
  planar reflectors: total unfolded path length); curved surfaces need the GO divergence
  factor (out of scope until required).

## Assumptions and validity

- Far field: `d ≫ λ` and `d > 2 D_ant² / λ`.
- No atmospheric absorption or refraction (negligible at 3.5 GHz for street-scale distances;
  at 28 GHz gaseous absorption is of order 0.1 dB/km and small at these ranges — to be
  quantified with ITU-R P.676 before being neglected in M7).

## Numerical notes

- Compute `d` and phase in FP64 from interaction points; reduce `k d` modulo 2π only at the
  end, in FP64. See precision policy in `PROJECT.md` §4.

## References

- H. T. Friis, "A Note on a Simple Transmission Formula," *Proc. IRE*, 34(5), 1946.
- ITU-R P.525 (free-space attenuation).
