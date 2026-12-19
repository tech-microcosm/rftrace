# Conventions — Units, Frames, Phase

**Status:** accepted — normative per [ADR-010](../decisions.md) (2026-12-06).

## Units

SI throughout: metres, seconds, hertz, radians, watts; dB quantities are explicitly suffixed
(`_db`, `_dbm`). Speed of light `c = 299 792 458 m/s` (exact). `ε0` from CODATA (value pinned in code).

## Coordinate system

- Right-handed Cartesian, **z up**, metres. Scenes are stored relative to a documented local
  origin near the scene centre (FP64); any geodetic/UTM origin is metadata only.
- Spherical angles: zenith `θ ∈ [0, π]` from +z, azimuth `φ ∈ (−π, π]` from +x toward +y
  (consistent with 3GPP TR 38.901 global coordinate system).
- Surface normals of closed buildings point outward; triangle winding counter-clockwise when
  viewed from the outside.

## Time-harmonic and phase convention

- `exp(+jωt)` time dependence (engineering convention). Outgoing spherical wave ∝ `exp(−jkr)/r`.
- Channel coefficients follow `h(f) = Σ_p a_p(f) exp(−j2πf τ_p)`, consistent with this convention.
- Complex permittivity `ε_r = ε' − jε''`, with `ε'' = σ/(ω ε0)`.
- Square roots of complex quantities use the branch with `Im ≤ 0` (decaying waves).

## Polarization bases (to be completed with the reflection model)

- Per interaction: TE (⊥, perpendicular to plane of incidence) and TM (∥) unit vectors with
  `ê_⊥ = k̂_i × n̂ / |k̂_i × n̂|`; the sign convention for `Γ_∥` is stated in
  `specular-reflection.md` because published conventions differ.
- Normal incidence (`k̂_i ∥ n̂`) requires an explicit tie-break basis.
