//! Future basis / transform search.
//!
//! Later we want to find a transform (SVD, Fourier, rotation) in which a
//! skill's weights become sparse. Phase 1 only records the hook.

/// Placeholder for a named basis.
#[derive(Debug, Clone)]
pub struct Basis {
    pub name: String,
}

/// TODO: search for a basis where knockout-confirmed weights are sparse.
pub fn search_basis(_tensor: &str) -> Option<Basis> {
    None
}

/// TODO: looped-transformer support. A looped model reuses one block.
pub fn looped_transformer_supported() -> bool {
    false
}
