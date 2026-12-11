use bytemuck::{Pod, Zeroable};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use thiserror::Error;

pub const KFLW_MAGIC: [u8; 8] = *b"KFLW0001";
pub const KFLW_VERSION: u32 = 1;

// Node flags bit definitions
pub const FLAG_IS_KINASE: u16 = 1 << 0;
pub const FLAG_IS_TF: u16 = 1 << 1;
pub const FLAG_IS_DRUGGABLE: u16 = 1 << 2;

// Trust tiers matching AlphaFold Kinome's 5-tier abstention scale
pub const TRUST_VERY_LOW_ABSTAIN: u8 = 0;
pub const TRUST_LOW: u8 = 1;
pub const TRUST_MEDIUM: u8 = 2;
pub const TRUST_HIGH: u8 = 3;
pub const TRUST_VERY_HIGH: u8 = 4;

#[derive(Debug, Error)]
pub enum KflwError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid .kflw magic header")]
    BadMagic,
    #[error("Unsupported .kflw version {0}")]
    UnsupportedVersion(u32),
    #[error("File truncated or misaligned: {0}")]
    CorruptLayout(String),
    #[error("SHA-256 integrity verification failed")]
    ChecksumMismatch,
}

/// 80 bytes, 8-byte aligned, zero padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_nodes: u32,
    pub num_edges: u64,
    pub nodes_offset: u64,
    pub row_ptr_offset: u64,
    pub edges_offset: u64,
    pub payload_sha256: [u8; 32],
}

/// 16 bytes, 8-byte aligned, zero padding (4 nodes per 64B cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct NodeMeta {
    pub tissue_mask: u64,
    pub loc_mask: u16,
    pub flags: u16,
    pub external_id: u32,
}

/// 16 bytes, 4-byte aligned, zero padding (4 edges per 64B cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedEdge {
    pub dst_node: u32,
    pub prob: f32,
    pub site_pos: u16,
    pub site_aa: u8,
    pub trust_tier: u8,
    pub sign_score: i8,
    pub source_flags: u8,
    pub site_conf_x100: u16,
}

/// Compiles sorted CSR arrays into a checksummed, zero-copy .kflw binary file.
pub fn write_kflw<P: AsRef<Path>>(
    path: P,
    nodes: &[NodeMeta],
    row_ptr: &[u64],
    edges: &[PackedEdge],
) -> Result<[u8; 32], KflwError> {
    if row_ptr.len() != nodes.len() + 1 {
        return Err(KflwError::CorruptLayout(
            "row_ptr.len() must equal nodes.len() + 1".into(),
        ));
    }
    if *row_ptr.last().unwrap_or(&0) as usize != edges.len() {
        return Err(KflwError::CorruptLayout(
            "row_ptr last entry does not match edges.len()".into(),
        ));
    }

    let nodes_bytes = bytemuck::cast_slice::<NodeMeta, u8>(nodes);
    let row_ptr_bytes = bytemuck::cast_slice::<u64, u8>(row_ptr);
    let edges_bytes = bytemuck::cast_slice::<PackedEdge, u8>(edges);

    let mut hasher = Sha256::new();
    hasher.update(nodes_bytes);
    hasher.update(row_ptr_bytes);
    hasher.update(edges_bytes);
    let digest: [u8; 32] = hasher.finalize().into();

    let header_size = std::mem::size_of::<FileHeader>() as u64;
    let nodes_offset = header_size;
    let row_ptr_offset = nodes_offset + nodes_bytes.len() as u64;
    let edges_offset = row_ptr_offset + row_ptr_bytes.len() as u64;

    let header = FileHeader {
        magic: KFLW_MAGIC,
        version: KFLW_VERSION,
        num_nodes: nodes.len() as u32,
        num_edges: edges.len() as u64,
        nodes_offset,
        row_ptr_offset,
        edges_offset,
        payload_sha256: digest,
    };

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(bytemuck::bytes_of(&header))?;
    w.write_all(nodes_bytes)?;
    w.write_all(row_ptr_bytes)?;
    w.write_all(edges_bytes)?;
    w.flush()?;

    Ok(digest)
}