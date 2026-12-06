//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod sgd5;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
}

/// Builds we support: the patches at fixed places of the image (output size,
/// render scale, range allocator, ...) are made for these.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "1.0.2.1",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUILD_1_0_2_1_HASH: &str =
        "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    #[test]
    fn identifies_known_1_0_2_1_build_case_insensitively() {
        let lower = identify(BUILD_1_0_2_1_HASH).expect("1.0.2.1 build must be recognized");
        assert_eq!(lower.label, "1.0.2.1");
        assert_eq!(lower.blake3, BUILD_1_0_2_1_HASH);

        let upper_hex = BUILD_1_0_2_1_HASH.to_ascii_uppercase();
        let upper = identify(&upper_hex).expect("uppercase hex must match 1.0.2.1");
        assert_eq!(upper.label, "1.0.2.1");
    }

    #[test]
    fn unknown_build_hash_returns_none() {
        assert!(identify("0000000000000000000000000000000000000000000000000000000000000000").is_none());
        assert!(identify("").is_none());
    }
}
