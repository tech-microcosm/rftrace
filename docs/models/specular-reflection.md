# Specular Reflection — Fresnel Coefficients for a Homogeneous Half-Space

**Status:** proposed · **Implementation:** — · **Validation:** V-RF-01, V-2R-01, V-IM-01 (planned)

## Purpose

Complex reflection of a locally plane wave at a smooth planar interface between free space and
a homogeneous, non-magnetic, possibly lossy medium. First-order model for walls and ground in
Stage 2.

## Equations (`exp(+jωt)`, incidence angle `θ` from the surface normal)

With `η = ε_r = ε' − j σ/(ω ε0)` and `s = sqrt(η − sin²θ)` (branch `Im s ≤ 0`):

- TE / perpendicular: `Γ_⊥ = (cos θ − s) / (cos θ + s)`
- TM / parallel: `Γ_∥ = (η cos θ − s) / (η cos θ + s)`

Sign convention for `Γ_∥` (field-direction definition) must be fixed together with the
polarization bases in `conventions.md`; with the form above, `Γ_∥ → +1` and `Γ_⊥ → −1` for a
perfect conductor, and `Γ_∥ = 0` at the Brewster angle `θ_B = atan(sqrt(ε'))` for a lossless
dielectric.

Reflected field: `E_r = (Γ_⊥ ê_⊥ ê_⊥ᵀ + Γ_∥ ê_∥^r ê_∥^{iT}) · E_i`, followed by free-space
propagation of the unfolded path.

## Assumptions and validity

- Planar, smooth surface (Rayleigh roughness criterion to be stated for each material);
  facet size ≫ λ and ≫ Fresnel-zone radius at the interaction point.
- Half-space (no back wall): walls of finite thickness need the slab model (M7) when the
  thickness is comparable to the penetration depth.
- Local plane-wave assumption (far field of source).
- Material parameters: ITU-R P.2040 tabulated `ε' = a f^b`, `σ = c f^d` (f in GHz) within the
  per-material frequency ranges stated in the Recommendation (pinned revision TBD).

## Numerical notes

- Near grazing (`θ → π/2`) `cos θ − s` suffers cancellation; evaluate in FP64 and test (V-RF-01).
- Complex square-root branch must be enforced explicitly, not left to library defaults.

## References

- C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012 (ch. 5).
- ITU-R P.2040, "Effects of building materials and structures on radiowave propagation above about 100 MHz."
- T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2nd ed. (two-ray model).
