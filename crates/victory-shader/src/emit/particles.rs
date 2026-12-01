//! The dust in rooms: its small bright motes softened above a knee
//! (`VICTORY_PARTICLE_KNEE`, off by default; [`super::super::particle_knee`];
//! VIctory-NVIDIA 2156).

use super::{
    Barycentric, Bin, Export, HwStage, KeptOutputs, Lower, Lowered, Parts, ShaderError, Target, V,
    Val, Value, Why,
};

/// [`super::lower_pruned`] of the program of the container with `digest`: that
/// of the dust has its small bright motes softened (of two materials with one
/// name only this one).
pub(in crate::emit) fn lower_container_pruned(
    parts: &Parts,
    digest: [u8; 16],
    keep: Option<&KeptOutputs>,
) -> Result<Lowered, ShaderError> {
    const DUST: [u8; 16] = [
        0x5a, 0xff, 0x83, 0x7f, 0x99, 0xef, 0xce, 0x46, 0xe9, 0xb8, 0xbd, 0x74, 0xd1, 0x18, 0x3b,
        0xbe,
    ];
    if digest == DUST
        && parts.native.stage == HwStage::Ps
        && let Some(knee) = super::super::particle_knee()
    {
        return super::lower_with_particles(
            parts,
            super::counted_in_threads(parts),
            keep,
            Some(knee),
        );
    }
    super::lower_pruned(parts, keep)
}

/// What an export's colours are multiplied with, or what of them is let
/// through in place of it.
#[derive(Clone, Copy)]
pub(super) enum Softened {
    Light(V),
    Through(V),
}

impl Lower<'_> {
    /// How export `e` of block `b` is softened, if it is.
    pub(super) fn particle_export(&mut self, b: usize, e: &Export) -> Result<Option<Softened>, Why> {
        let (Some(knee), Some(weight)) = (self.particle_knee, self.small_particle_weight) else {
            return Ok(None);
        };
        match (e.target, e.values) {
            (Target::Color(0), [Some(r), Some(g), Some(blue), _]) => {
                let scale = self.particle_light_scale([r, g, blue], knee, weight)?;
                self.particle_source_scale = Some((b, scale));
                Ok(Some(Softened::Light(scale)))
            }
            (Target::Color(1), _) => {
                let Some((_, scale)) = self.particle_source_scale.filter(|(source, _)| *source == b)
                else {
                    return Ok(None);
                };
                let one = self.s.m.f32(1.0_f32.to_bits());
                Ok(Some(Softened::Through(
                    self.s.m.bin(self.cur, Bin::Sub, one, scale),
                )))
            }
            _ => Ok(None),
        }
    }

    /// Colour `x` of an export softened so.
    pub(super) fn particle_value(&mut self, how: Option<Softened>, x: V) -> V {
        match how {
            None => x,
            Some(Softened::Light(scale)) => self.s.m.bin(self.cur, Bin::Mul, x, scale),
            // The blend is source + transmission * background: with the
            // source scaled by w, transmission T becomes T + (1-w)(1-T) (a
            // faint mote then cuts no dark hole into what is behind).
            Some(Softened::Through(loss)) => {
                let one = self.s.m.f32(1.0_f32.to_bits());
                let absorbed = self.s.m.bin(self.cur, Bin::Sub, one, x);
                let restored = self.s.m.bin(self.cur, Bin::Mul, loss, absorbed);
                self.s.m.bin(self.cur, Bin::Add, x, restored)
            }
        }
    }

    /// Measure the primitive before the title's divergent discard paths. The
    /// Jacobian of two barycentric coordinates estimates the reciprocal area
    /// of the billboard in screen pixels (exact for a camera-facing quad).
    pub(super) fn particle_footprint(&mut self) -> Result<V, Why> {
        let Val::I32(i) = self.barycentric(Barycentric::PerspectiveCenter, 0) else {
            return Err("a particle's barycentric i");
        };
        let Val::I32(j) = self.barycentric(Barycentric::PerspectiveCenter, 1) else {
            return Err("a particle's barycentric j");
        };
        let (i, j) = (self.as_float(i), self.as_float(j));
        let (ix, iy) = (self.unary(83, i), self.unary(84, i));
        let (jx, jy) = (self.unary(83, j), self.unary(84, j));
        let c = self.cur;
        let a = self.s.m.bin(c, Bin::Mul, ix, jy);
        let b = self.s.m.bin(c, Bin::Mul, iy, jx);
        let det = self.s.m.bin(c, Bin::Sub, a, b);
        let inv_area = self.unary(6, det);
        // Full weight below 16 pixels, fading to zero by 64 pixels.
        let wide = self.s.m.f32((1.0_f32 / 64.0).to_bits());
        let ramp = self.s.m.f32((64.0_f32 / 3.0).to_bits());
        let distance = self.s.m.bin(c, Bin::Sub, inv_area, wide);
        let weight = self.s.m.bin(c, Bin::Mul, distance, ramp);
        Ok(self.unary(7, weight))
    }

    /// Compute one hue-preserving scale from the bright tail of the source.
    fn particle_light_scale(&mut self, rgb: [Value; 3], knee: f32, weight: V) -> Result<V, Why> {
        let (r, g, b) = (
            self.float_of(rgb[0])?,
            self.float_of(rgb[1])?,
            self.float_of(rgb[2])?,
        );
        let rg = self.binary(35, r, g);
        let peak = self.binary(35, rg, b);
        let c = self.cur;
        let one = self.s.m.f32(1.0_f32.to_bits());
        let knee = self.s.m.f32(knee.to_bits());
        let safe_peak = self.binary(35, peak, knee);
        // For peak > knee the curve is 2*knee - knee*knee/peak, with
        // value and slope continuous at knee. A dim particle has scale 1.
        let ratio = self.s.m.bin(c, Bin::SDiv, knee, safe_peak);
        let lost = self.s.m.bin(c, Bin::Sub, one, ratio);
        let lost_squared = self.s.m.bin(c, Bin::Mul, lost, lost);
        let loss = self.s.m.bin(c, Bin::Mul, weight, lost_squared);
        Ok(self.s.m.bin(c, Bin::Sub, one, loss))
    }
}
