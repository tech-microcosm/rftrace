# Model Registry

Each physical/propagation model has one entry. Status: **proposed** → **implemented** →
**validated** (only after its validation cases pass) → **deprecated**.

| Model | Entry | Status | Implementation | Validation |
|---|---|---|---|---|
| Conventions (units, frames, phase) | [conventions.md](conventions.md) | accepted (ADR-010) | — | — |
| Free-space propagation | [free-space.md](free-space.md) | proposed | — | V-FS-01 |
| Specular reflection (Fresnel, half-space) | [specular-reflection.md](specular-reflection.md) | proposed | — | V-RF-01, V-2R-01, V-IM-01 |
| Slab transmission | — | planned (M7) | — | V-TR-01 |
| Edge diffraction (UTD) | — | planned (M7) | — | V-UTD-01 |
| Material parameters (ITU-R P.2040) | — | planned (M7) | — | — |
| Antenna patterns & polarization | — | planned (M7) | — | V-PO-01 |
| MIMO channel assembly | — | planned (M8) | — | V-MIMO-01 |

Statistical channel models (3GPP TR 38.901) are **not** part of this registry's propagation
physics; they are used only as scenario definitions and statistical comparison references.
